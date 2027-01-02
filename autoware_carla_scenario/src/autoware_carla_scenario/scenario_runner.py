"""Top-level scenario runner integrating all sub-components."""

from __future__ import annotations

import logging
import math
import time
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Collection,
    Dict,
    Optional,
    Union,
    cast,
)

import typesafe_carla.carla as carla

from .actions._trajectory_run import forget_walkers
from .actions.environment import forget_tire_friction, forget_weather_conditions
from .actions.replay_traffic import forget_replay_roles
from .actions.spawn import SpawnAction, clear_props
from .conditions.spawn_refused import SpawnRefusedCondition
from .entity.ego import EgoVehicle
from .entity._walker_ai import forget_all, seed_navigation
from .adversity_activity import clear_adversities
from .entity.registry import (
    clear_entities,
    register_entity,
    register_vehicle_entity,
)
from .conditions import (
    ComparisonRule,
    ElapsedTimeCondition,
    EntityExistenceCondition,
    MetricCondition,
    NotCondition,
    OrCondition,
    ScenarioResult,
    StickyCondition,
    TimeoutCondition,
)
from .conditions.base import (
    BaseCondition,
    ConditionStatus,
    find_actor_by_role_name,
    is_post_run,
)
from .actions.base import check_required_blueprints, reset_control_slots
from .perception_fault import reset_perception_faults
from .constants import (
    DEFAULT_TM_PORT,
    EGO_ROLE_NAME,
    FIXED_DELTA_SECONDS,
    tick_multiple,
)
from .debug_markers import DebugMarkers
from .ego_route import EgoRoute
from .failure import Failure, FailureCategory, InvalidRun, progress_detail
from .maps.opendrive import install_xodr, map_asset_env_var, map_asset_path
from .maps.resolver import _short_map_name
from .coordinate.map_manager import run_carla_map
from .coordinate.poses import CarlaWorldPose
from .coverage.collector import CoverageCollector, prepare_measures
from .measures import set_measured_scenario
from .metric_frames import FrameRecorder
from .metrics import (
    BUILT_IN_METRICS,
    ego_progress,
    reset_ego_progress,
    track_ego_progress,
)
from .odd import OddCase, OddDefinition, reset_probes, resolve_odd
from .coordinate.transform import _clear_clamped_s_warnings, to_opendrive
from .entity.vehicle_entity import _clear_entry_speeds, _set_warmup_done
from .entity_role import canonical_role_name, held_actor_lookups
from .ego_base_link import clear_ego_base_link
from .ego_localization import clear_ego_localization
from .scenario_base import BaseScenario
from .signals.registry import clear_signal_controllers
from .coordinate.traffic_light_arrows import clear_green_arrows
from .number_settings import finite_number_setting
from .run_timeout import check_run_timeout
from .seed import check_seed, set_run_seed
from .server import CarlaServerManager
from .traffic.base import DrivenEntity, TrafficBackend, TrafficContext
from .traffic.driven import BackendDriven
from .value_text import shown
from .world_reset import (
    RESET_RELOAD,
    RESET_SOFT,
    WorldBaseline,
    capture_baseline,
    check_world_reset,
    episode_of,
    lights_switched,
    ready_to_destroy,
    reload_current_map,
    same_episode,
    short_map_name,
    soft_reset_world,
)
from .traffic.config import TrafficManagerBackendConfig
from .traffic.traffic_manager import TrafficManagerBackend
from .rerun import RerunConverter, recording_path
from .run_outputs import (
    COVERAGE_SUFFIX,
    RESULT_SUFFIX,
    TRAJECTORY_SUFFIX,
    run_outputs_exist,
)
from .t4 import T4Recorder, T4Recording
from .t4_scene import T4SceneExporter
from .visibility import forget_visibility
from .traffic.parameters import record_run_parameters
from .trajectory_recorder import TrajectoryRecorder

if TYPE_CHECKING:
    from .driver.control_output import ControlOutput
    from .collision_events import CollisionEventMonitor
    from .prepare import BackendPreparer

logger = logging.getLogger(__name__)


#: Log ego OpenDRIVE position every N ticks (~1 s at 20 Hz).
_CONDITION_LOG_INTERVAL: int = 20


#: The rules under which an :class:`ElapsedTimeCondition` holds from its
#: duration on, and so fires on every tick from then (#4494).
_FROM_THE_DURATION_ON: tuple[ComparisonRule, ...] = (
    ComparisonRule.GREATER_THAN,
    ComparisonRule.GREATER_THAN_OR_EQUAL,
)

#: The rules under which one holds only *until* its duration: a NOT with
#: ``holds_when_pending`` around one holds from the duration on (#4494).
_UNTIL_THE_DURATION: tuple[ComparisonRule, ...] = (
    ComparisonRule.LESS_THAN,
    ComparisonRule.LESS_THAN_OR_EQUAL,
)


def _bounds_the_run(condition: BaseCondition) -> bool:
    """Whether *condition*, as a pass or a fail condition, ends the run by a
    timeout.

    The runner ends the run on the first tick a pass or a fail condition
    reports anything at all, so the same composites count on either side
    (#2382): a pass-side timeout ends the run as a pass.  Exactly these
    count:

    - a bare :class:`TimeoutCondition`;
    - a bare :class:`ElapsedTimeCondition` whose rule is ``GREATER_THAN`` or
      ``GREATER_THAN_OR_EQUAL`` -- it fires on every tick from its duration
      on, as a timeout does, only as a pass ("drive for 90 s", #4494).  Under
      ``LESS_THAN`` or ``LESS_THAN_OR_EQUAL`` it holds from the first tick
      and stops at its duration, and under ``EQUAL_TO`` only around it, so
      neither counts;
    - an :class:`OrCondition` with a child that counts -- an OR fires as soon
      as any child does;
    - a :class:`StickyCondition` whose child counts -- it hands on the
      child's failure as it comes (it latches only a *pass*);
    - a :class:`NotCondition` whose child counts, unless it is
      ``holds_when_pending`` -- the default NOT fires on the tick its child
      does, turning a timeout's failure into a pass, which is what its
      docstring recommends it for (#2685), and an elapsed time's pass into a
      failure;
    - a ``holds_when_pending`` :class:`NotCondition` of a bare
      :class:`ElapsedTimeCondition` whose rule is ``LESS_THAN`` or
      ``LESS_THAN_OR_EQUAL`` -- the child fires until its duration and is
      pending from then on, so the NOT holds from the duration on.

    Nothing else does, on purpose.  An AND holding a timeout fires only on
    some *other* state of the world, which is a condition on the timeout,
    not a limit on the run; a ``holds_when_pending`` NOT is pending once its
    child has fired, so around a timeout (or an elapsed time that counts) it
    stops firing when the timeout runs out; a :class:`PersistentCondition`
    resets on every failure its child reports, so around a bare timeout it
    never fires at all (around a default NOT of one it fires its window
    after the timeout, and that does not count either: write the NOT alone
    for a pass at the timeout).  An elapsed time that counts does not count
    under an AND or a ``holds_when_pending`` NOT either, for the same
    reasons.  Under a :class:`PersistentCondition` one does fire, its window
    after its duration, but it is left to the default, for simplicity, as a
    timeout's is: write it alone for a pass at its duration.  The logical
    NOT of one that holds until its duration, above, is the only case a
    timeout has no match for.

    A :class:`TimeoutCondition` whose timeout is not finite (NaN, or
    infinity) does not count either: it never fires, so it bounds nothing,
    and the default timeout is still added.  Its constructor refuses one;
    this guards a timeout changed after construction.  An
    :class:`ElapsedTimeCondition`'s duration cannot be changed so: its
    comparison is frozen and refuses one too.
    """
    if isinstance(condition, TimeoutCondition):
        return math.isfinite(condition.timeout_seconds)
    if isinstance(condition, ElapsedTimeCondition):
        return condition._comparison.rule in _FROM_THE_DURATION_ON
    if isinstance(condition, OrCondition):
        return any(_bounds_the_run(child) for child in condition._conditions)
    if isinstance(condition, StickyCondition):
        return _bounds_the_run(condition._condition)
    if isinstance(condition, NotCondition):
        child = condition._condition
        if condition._holds_when_pending:
            return (
                isinstance(child, ElapsedTimeCondition)
                and child._comparison.rule in _UNTIL_THE_DURATION
            )
        return _bounds_the_run(child)
    return False


def _register_default_timeout(
    scenario: BaseScenario, timeout_seconds: float, scenario_name: str
) -> bool:
    """Give *scenario* the runner's default timeout, unless it has its own.

    A scenario that registers a timeout condition has said how long it runs
    -- a red light that turns green after a drawn delay needs that delay and
    then some, however short the run's default is -- so the default would
    only cut it short.  That holds for a pass condition as much as for a fail
    one (#2382): a scenario that passes when its timeout runs out (the
    ``lane_change`` example expecting no lane change) ends there, and a
    default fail timeout could only fail it first.  A scenario that registers
    none is given the default, so that no run goes on forever.  What counts
    as a timeout of its own, on either side, is :func:`_bounds_the_run`: an
    :class:`ElapsedTimeCondition` pass that holds from its duration on ("drive
    for 90 s") counts as one too (#4494).

    So the runner's ``timeout_seconds``, ``run_scenario(timeout_seconds=...)``
    and ``ScenarioQueue.add(timeout_seconds=...)`` -- the run's
    ``scenario.timeout_seconds`` -- do not apply to a scenario with a timeout
    of its own (a :class:`~autoware_carla_scenario.declarative.DeclarativeScenario`
    always has one: its document's).  A sweep still has the wall-clock
    ``sweep.job_timeout_seconds`` guard over every job.

    Registered after ``ego_existence``, as the last fail condition: on a tick
    where several fire, the result names the first.  A retry of the same
    scenario object starts without the earlier attempt's registrations
    (:meth:`BaseScenario._reset_registrations`), so it is given the default
    again, once.

    Returns:
        Whether the default was registered.
    """
    if any(_bounds_the_run(c) for c in scenario._pass_conditions) or any(
        _bounds_the_run(c) for c in scenario._fail_conditions
    ):
        logger.info(
            "[%s] Scenario registers its own timeout; the default of %.1fs "
            "is not added",
            scenario_name,
            timeout_seconds,
        )
        return False
    scenario.register_fail_condition(
        TimeoutCondition(timeout_seconds, label="default_timeout")
    )
    return True


def _map_name_of(world: "carla.World") -> str:
    """Return the loaded map's name, or an empty string if CARLA will not say.

    Only ever used to tell a traffic backend which map it joined, so a server
    that refuses the question is worth a blank rather than a failed run.
    """
    try:
        # The run's map, held for the batch: get_map() would build a whole new
        # one (hundreds of MB on a large map) just for its name.
        return str(run_carla_map(world).name)
    except Exception:  # pragma: no cover - defensive; CARLA-side failure
        logger.warning("Could not read the loaded map name", exc_info=True)
        return ""


def _log_ego_opendrive_position(
    world: "carla.World",
    scenario_name: str,
    elapsed: float,
    tick_count: int,
) -> None:
    """Log the ego vehicle's current OpenDRIVE road/lane position."""
    ego = find_actor_by_role_name(world, EGO_ROLE_NAME)
    if ego is None:
        logger.warning(
            "[%s] tick=%d t=%.2fs ego actor NOT FOUND (destroyed?)",
            scenario_name,
            tick_count,
            elapsed,
        )
        return

    loc = ego.get_location()
    try:
        od = to_opendrive(CarlaWorldPose(x=loc.x, y=loc.y, z=loc.z))
        logger.info(
            "[%s] tick=%d t=%.2fs ego CARLA(%.1f, %.1f, %.1f) -> "
            "OpenDRIVE road='%s' lane=%d s=%.1f",
            scenario_name,
            tick_count,
            elapsed,
            loc.x,
            loc.y,
            loc.z,
            od.road_id,
            od.lane_id,
            od.s,
        )
    except (ValueError, KeyError, IndexError, RuntimeError) as exc:
        logger.warning(
            "[%s] tick=%d t=%.2fs ego at (%.1f, %.1f, %.1f) — "
            "failed to convert to OpenDRIVE: %s",
            scenario_name,
            tick_count,
            elapsed,
            loc.x,
            loc.y,
            loc.z,
            exc,
        )


def _status_label(role: str, index: int, cond: BaseCondition) -> str:
    """A condition's label in the run's statuses: ``fail[2](late)``."""
    return f"{role}[{index}]({cond.label})"


def _failure(
    condition: str,
    category: FailureCategory,
    at: float,
    message: str,
    statuses: list[ConditionStatus],
) -> Failure:
    """Why a run failed: by *condition* (its :func:`_status_label`, ``""``
    for none), of *category*, at *at* seconds, with *message*; the other fail
    conditions that held, from *statuses*.  A run out of time says how the ego ended it
    (:func:`~autoware_carla_scenario.failure.progress_detail`)."""
    detail: Optional[str] = None
    if category == FailureCategory.PROGRESS:
        progress = ego_progress()
        if progress is not None:
            detail = progress_detail(progress[0], progress[1])
    also = [
        status.label
        for status in statuses
        if status.role == "fail" and status.satisfied and status.label != condition
    ]
    return Failure(
        condition=condition,
        category=category,
        at=at,
        message=message,
        detail=detail,
        also_triggered=also,
    )


def _invalid_conditions(scenario: BaseScenario) -> list[BaseCondition]:
    """*scenario*'s invalid conditions
    (:meth:`~BaseScenario.register_invalid_condition`); none for a stand-in
    scenario that keeps no list of them."""
    conditions = getattr(scenario, "_invalid_conditions", None)
    return conditions if isinstance(conditions, list) else []


def _invalid_result(
    condition: str,
    elapsed: float,
    message: str,
    statuses: list[ConditionStatus],
) -> ScenarioResult:
    """The result of a run invalid condition *condition* (its
    :func:`_status_label`) ended at *elapsed* seconds, saying *message*: it
    did not test its scenario.  Not a pass (``passed`` is ``False``) and not a
    failure (no ``failure``); the fail conditions that held on that tick, from
    *statuses*, are named in its ``also_triggered``."""
    also = [
        status.label
        for status in statuses
        if status.role == "fail" and status.satisfied
    ]
    return ScenarioResult(
        passed=False,
        message=message,
        elapsed_seconds=elapsed,
        condition_statuses=statuses,
        invalid=InvalidRun(
            condition=condition, at=elapsed, message=message, also_triggered=also
        ),
    )


def _termination_result(
    reason: Optional[str],
    elapsed: float,
    statuses: list[ConditionStatus],
) -> ScenarioResult:
    """The result of a run its ego ended (``termination_requested``), with
    *reason* (its ``termination_reason``) at *elapsed* seconds and the
    condition *statuses*: a failure of the DRIVER category, by no condition.
    An early stop is not a pass, whether the ego asked during the run or
    while the run waited for it."""
    message = "Ego entity requested session termination" + (
        "" if reason is None else f": {reason}"
    )
    return ScenarioResult(
        passed=False,
        message=message,
        elapsed_seconds=elapsed,
        condition_statuses=statuses,
        failure=_failure("", FailureCategory.DRIVER, elapsed, message, statuses),
    )


def _build_condition_status(
    cond: "BaseCondition",
    index: int,
    role: str,
    world: "carla.World",
    elapsed: float,
) -> ConditionStatus:
    """Build a :class:`ConditionStatus` for a single condition.

    Args:
        cond: The condition instance.
        index: Positional index within its role group (pass or fail).
        role: ``"pass"`` or ``"fail"``.
        world: CARLA world.
        elapsed: Elapsed time in seconds.
    """
    cond_type = type(cond).__name__
    if is_post_run(cond):
        # Judged once the run is over (_judge_metrics), not checked here:
        # what the judgement found, that it was not judged and why, or that
        # there has been no judgement yet.
        details = cond.get_details()
        if cond._last_satisfied:
            message = cond._last_message
        elif details.get("judged") is False:
            message = f"not judged: {details.get('reason', '')}"
        elif "ng_seconds" in details:
            message = "not triggered"
        else:
            message = "judged after the run"
        return ConditionStatus(
            label=_status_label(role, index, cond),
            satisfied=cond._last_satisfied,
            message=message,
            condition_type=cond_type,
            role=role,
            details=details,
        )
    check = cond.check(world, elapsed)
    details = cond.get_details()

    if check is not None:
        satisfied = True
        message = check.message
    else:
        satisfied = False
        message = "not yet satisfied" if role == "pass" else "not triggered"

    return ConditionStatus(
        label=_status_label(role, index, cond),
        satisfied=satisfied,
        message=message,
        condition_type=cond_type,
        role=role,
        details=details,
    )


def _condition_statuses(
    scenario: "BaseScenario",
    world: "carla.World",
    elapsed: float,
    scenario_name: str,
) -> list[ConditionStatus]:
    """Snapshot current status of all pass, fail and invalid conditions.

    Each condition is checked once and the result is recorded as a
    :class:`ConditionStatus`.  The statuses are also logged for
    real-time visibility.
    """
    statuses: list[ConditionStatus] = []

    for i, cond in enumerate(scenario._pass_conditions):
        status = _build_condition_status(cond, i, "pass", world, elapsed)
        if status.satisfied:
            logger.info(
                "[%s]   %s: OK — %s", scenario_name, status.label, status.message
            )
        else:
            logger.info("[%s]   %s: PENDING", scenario_name, status.label)
        statuses.append(status)

    for i, cond in enumerate(scenario._fail_conditions):
        status = _build_condition_status(cond, i, "fail", world, elapsed)
        if status.satisfied:
            logger.info(
                "[%s]   %s: TRIGGERED — %s",
                scenario_name,
                status.label,
                status.message,
            )
        statuses.append(status)

    for i, cond in enumerate(_invalid_conditions(scenario)):
        status = _build_condition_status(cond, i, "invalid", world, elapsed)
        if status.satisfied:
            logger.info(
                "[%s]   %s: HELD (the run is invalid) — %s",
                scenario_name,
                status.label,
                status.message,
            )
        statuses.append(status)

    return statuses


def _collision_event_monitor(backend: TrafficBackend) -> "CollisionEventMonitor":
    """The run's :class:`~autoware_carla_scenario.collision_events.CollisionEventMonitor`:
    the road users' own collisions and falls, logged, not judged; a fallen
    walker *backend* put in the world is taken back from it."""
    from .collision_events import CollisionEventMonitor  # noqa: PLC0415

    return CollisionEventMonitor(traffic_backend=backend)


def _prepare_conditions(
    scenario: BaseScenario, world: "carla.World", scenario_name: str
) -> None:
    """Prepare every pass, fail and invalid condition of the run
    (:meth:`~autoware_carla_scenario.conditions.base.BaseCondition.prepare`),
    just before its vehicles are released: a collision sensor attached then
    hears the brake-release ticks and the tick loop's first, which no
    condition is checked before (#3122).  A condition whose prepare raises is
    logged, and the others are still prepared; it sets itself up on its first
    check instead."""
    conditions: list[BaseCondition] = (
        scenario._pass_conditions
        + scenario._fail_conditions
        + _invalid_conditions(scenario)
    )
    for condition in conditions:
        try:
            condition.prepare(world)
        except Exception:  # noqa: BLE001 - the rest must still be prepared
            logger.warning(
                "[%s] Preparing condition %s failed",
                scenario_name,
                condition.label,
                exc_info=True,
            )


def _metric_recorder(scenario: BaseScenario) -> Optional[FrameRecorder]:
    """What records the run's frames for its MetricConditions, judged once it
    is over (:mod:`~autoware_carla_scenario.metric_batch`), and for the metrics
    it records unjudged (``metrics.record``,
    :attr:`BaseScenario._recorded_metrics`); ``None`` when it has neither."""
    if not scenario._recorded_metrics and not any(
        is_post_run(c) for c in scenario._fail_conditions
    ):
        return None
    return FrameRecorder()


def _recorded_keys(
    scenario: BaseScenario,
    judged_keys: list[str],
    evaluates: Callable[[str], bool],
    scenario_name: str,
) -> list[str]:
    """The metrics *scenario* records unjudged (``metrics.record``,
    :attr:`BaseScenario._recorded_metrics`) that are not among *judged_keys*:
    computed best effort beside them (docs/metrics.md, "Recording metrics
    without judging them").  A heavy one with the heavy metrics off
    (*evaluates* says) is left out with a warning."""
    keys: list[str] = []
    for key in scenario._recorded_metrics:
        if key in judged_keys:
            continue
        if evaluates(key):
            keys.append(key)
        else:
            logger.warning(
                "[%s] Metric %s not recorded: it is a heavy metric, and the "
                "heavy metrics are off (metrics.heavy)",
                scenario_name,
                key,
            )
    return keys


def _as_bool(value: Optional[float]) -> Optional[bool]:
    """A yes/no metric's reading as a boolean: ``None`` (and NaN) for one
    that read nothing."""
    if value is None or math.isnan(value):
        return None
    return value != 0.0


def _record_metrics(
    trajectory: Any,
    frames: list[Any],
    series: dict[str, Any],
    judged: list[tuple[int, MetricCondition]],
) -> None:
    """Write the metrics of *series* into the *trajectory* log, a ``metric``
    record per frame evaluated, and each condition of *judged* as
    ``condition`` records: whether its metric was NG, on its first frame and
    whenever that changed.  A yes/no metric (``Metric.boolean``) is written
    as ``true`` or ``false``, not ``1`` or ``0``."""
    frame_at = {frame.t: frame.frame for frame in frames}
    rows: dict[float, dict[str, Optional[Union[float, bool]]]] = {}
    for key, metric in series.items():
        boolean = key in BUILT_IN_METRICS and BUILT_IN_METRICS[key].boolean
        for t, value in zip(metric.times, metric.values):
            rows.setdefault(t, {})[key] = _as_bool(value) if boolean else value
    for t in sorted(rows):
        trajectory.record_metric(frame_at.get(t, 0), t, rows[t])
    for i, condition in judged:
        metric = series[condition.metric]
        last: Optional[bool] = None
        for t, value in zip(metric.times, metric.values):
            ng = condition.is_ng(value)
            if ng != last:
                trajectory.record_condition_at(
                    frame_at.get(t, 0), t, "fail", i, condition.label, ng
                )
                last = ng


def _judge_metrics(
    scenario: BaseScenario,
    recorder: Optional[Any],
    world: "carla.World",
    result: ScenarioResult,
    scenario_name: str,
    trajectory: Optional[Any] = None,
    *,
    ended_by_condition: bool,
) -> ScenarioResult:
    """Judge the run's MetricConditions on the metrics of the frames it
    recorded, computed now, on the run's map (still loaded); the run's result,
    failed by the first that fails when it fails earlier than the run ended,
    or on the run's last tick unless a pass or fail condition ended the run
    then (*ended_by_condition*; :func:`_merge_metric_verdicts`).

    The metrics, and each condition's NG frames, go into the run's
    *trajectory* log (its :class:`TrajectoryRecorder`), for its Rerun
    recording, which the converter draws them in.

    Raises:
        ~autoware_carla_scenario.commonroad.CommonRoadWorkerError: A CommonRoad
            metric is judged and its workers cannot be started or do not know
            it, one of them fails (exits, answers out of protocol, or does not
            answer in time), or the metric fails in every frame evaluated: a
            metric that read nothing does not pass the run.
        ~autoware_carla_scenario.metric_batch.MetricEvaluationError: Any
            other metric judged raised in every frame evaluated, for the same
            reason; or the route the route metrics read cannot be placed on
            the run's map.
    """
    if recorder is None:
        return result
    from .metric_batch import MetricEvaluationError, evaluate_metrics  # noqa: PLC0415

    from .commonroad.session import (  # noqa: PLC0415
        HEAVY_METRICS_ENV,
        commonroad_settings,
    )

    # A condition judged once the run is over is a MetricCondition (the one
    # class that carries the IS_POST_RUN marker).
    post_run = [
        (i, cast(MetricCondition, c))
        for i, c in enumerate(scenario._fail_conditions)
        if is_post_run(c)
    ]
    settings = commonroad_settings()
    judged: list[tuple[int, MetricCondition]] = []
    # Not judged: the run neither fails nor passes on them, and their
    # statuses say so (docs/metrics.md).
    skipped: list[tuple[int, MetricCondition]] = []
    for i, condition in post_run:
        metric = condition.metric
        if not settings.evaluates(metric):
            logger.warning(
                "[%s] Metric condition [%d](%s) not judged: %s is a heavy "
                "metric, and the heavy metrics are off (metrics.heavy, $%s)",
                scenario_name,
                i,
                condition.label,
                metric,
                HEAVY_METRICS_ENV,
            )
            condition.mark_not_judged("heavy metrics off")
            skipped.append((i, condition))
        else:
            judged.append((i, condition))
    if judged and not recorder.frames:
        # Nothing to judge on: a condition that read nothing must not hold.
        for i, condition in judged:
            logger.warning(
                "[%s] Metric condition [%d](%s) not judged: no frame recorded",
                scenario_name,
                i,
                condition.label,
            )
            condition.mark_not_judged("no frame recorded")
        skipped.extend(judged)
        judged = []
    keys = [c.metric for _, c in judged]
    recorded = (
        _recorded_keys(scenario, keys, settings.evaluates, scenario_name)
        if recorder.frames
        else []
    )
    series: dict[str, Any] = {}
    if keys or recorded:
        logger.info(
            "[%s] Computing %d metric(s) over %d recorded frames: %s",
            scenario_name,
            len(set(keys)) + len(recorded),
            len(recorder.frames),
            ", ".join(sorted(set(keys + recorded))),
        )
        # The route a route metric reads, placed on the run's map (still
        # loaded) when it was given in the map frame.  A route that cannot be
        # placed errs a judged run; one only recording leaves its route
        # metrics out.
        route = scenario.reference_route()
        placed = None
        try:
            placed = None if route is None else route.resolve()
        except ValueError as error:
            if judged:
                raise MetricEvaluationError(
                    f"the reference route of the route metrics cannot be "
                    f"placed on the run's map: {error}"
                ) from error
            logger.warning(
                "[%s] The reference route cannot be placed on the run's map: %s",
                scenario_name,
                error,
            )
        series = evaluate_metrics(
            recorder.frames,
            run_carla_map(world),
            keys + recorded,
            placed,
            best_effort=recorded,
        )
        if trajectory is not None:
            _record_metrics(trajectory, recorder.frames, series, judged)
    if not judged:
        statuses = _condition_statuses(
            scenario, world, result.elapsed_seconds, scenario_name
        )
        skipped_labels = {_status_label("fail", i, c) for i, c in skipped}
        return _merge_metric_verdicts(
            scenario,
            result,
            skipped_labels,
            None,
            statuses,
            ended_by_condition=ended_by_condition,
        )
    # The run's end, in the frames' time base: a metric sampled less often
    # than every tick counts its last sample until then.
    end: Optional[float] = recorder.frames[-1].t if recorder.frames else None
    first: Optional[tuple[int, BaseCondition, ScenarioResult]] = None
    for i, condition in judged:
        measured = series[condition.metric]
        verdict = condition.judge(measured.times, measured.values, end)
        if verdict is None:
            logger.info(
                "[%s] Metric condition [%d](%s) held: %s",
                scenario_name,
                i,
                condition.label,
                condition.get_details(),
            )
            continue
        logger.info(
            "[%s] Metric condition [%d](%s) TRIGGERED: %s",
            scenario_name,
            i,
            condition.label,
            verdict.message,
        )
        if first is None or verdict.elapsed_seconds < first[2].elapsed_seconds:
            first = (i, condition, verdict)
    statuses = _condition_statuses(
        scenario, world, result.elapsed_seconds, scenario_name
    )
    judged_labels = {_status_label("fail", i, c) for i, c in judged + skipped}
    return _merge_metric_verdicts(
        scenario,
        result,
        judged_labels,
        first,
        statuses,
        ended_by_condition=ended_by_condition,
    )


_INVALID_RUN_NOT_JUDGED = "the run was invalid"
"""Why an invalid run's MetricConditions are not judged
(:func:`_metrics_not_judged`): what its metrics read is not about its
scenario."""


def _metrics_not_judged(
    scenario: BaseScenario,
    world: "carla.World",
    result: ScenarioResult,
    reason: str,
) -> ScenarioResult:
    """*result*, a run whose MetricConditions are not judged, for *reason*:
    a run its live conditions already failed, once judging them raised
    (:func:`_judge_metrics`; the error, ``"<type>: <message>"``), or an
    invalid run, which skips judging them ("the run was invalid").  The
    verdict stands -- a metric can only fail a run, never pass a failed one
    (:func:`_merge_metric_verdicts`), nor judge a run that did not test its
    scenario -- and each MetricCondition is marked not judged, for *reason*,
    unless it was already for a reason of its own (the heavy metrics off),
    its status in *result* replaced in place; the other conditions'
    statuses are left as they were.

    Reads nothing off *world*: a MetricCondition's status does not, and the
    error may be a server that is gone (#3585)."""
    statuses: dict[str, ConditionStatus] = {}
    for i, c in enumerate(scenario._fail_conditions):
        if not is_post_run(c):
            continue
        condition = cast(MetricCondition, c)
        if condition.get_details().get("judged") is not False:
            condition.mark_not_judged(reason)
        status = _build_condition_status(
            condition, i, "fail", world, result.elapsed_seconds
        )
        statuses[status.label] = status
    result.condition_statuses = [
        statuses.pop(s.label, s) for s in result.condition_statuses
    ] + list(statuses.values())
    return result


def _merge_metric_verdicts(
    scenario: BaseScenario,
    result: ScenarioResult,
    judged_labels: set[str],
    first: Optional[tuple[int, BaseCondition, ScenarioResult]],
    statuses: list[ConditionStatus],
    *,
    ended_by_condition: bool,
) -> ScenarioResult:
    """The run's *result* once its MetricConditions are judged
    (:func:`_judge_metrics`): failed by *first*, the earliest failing one
    (its index, the condition and its verdict; ``None`` when none failed),
    when it fails earlier than the run ended -- passed or failed -- or on
    the tick it ended, unless a pass or fail condition ended it then
    (*ended_by_condition*); otherwise the run's own result, its statuses of
    the conditions *judged_labels* names now from *statuses*, and those that
    held added to its failure's other conditions, in the order they were
    registered.

    When a pass or fail condition (a timeout among them: the runner's
    default timeout is a fail condition) ended the run, the run's own
    outcome stands on that tick, as it does for the live conditions, which
    check pass before fail (docs/tutorial.md): a metric NG on the tick a
    pass condition held leaves the run passed, and one on the tick a live
    fail condition held leaves that its failure (#2590).  When none did --
    the scenario's ``is_done()`` or the ego's termination ended the run --
    every live fail condition was checked on that tick and none held, and
    one that had would have decided the run: a metric NG on it fails the run
    as that live fail condition would have (#3440).  "Earlier" is by over
    ``1e-9`` s, the runner's tick tolerance (ElapsedTimeCondition,
    MetricCondition), and "on the tick" within it: a frame's time is the
    tick's ``elapsed``, a verdict's past ``max_ng_seconds`` a sum from it."""
    if first is not None:
        earliest: tuple[int, BaseCondition, ScenarioResult] = first
        # A tie keeps the run's outcome only when a condition decided it.
        tie = -1e-9 if ended_by_condition else 1e-9
        if earliest[2].elapsed_seconds < result.elapsed_seconds + tie:
            i, condition, verdict = earliest
            return ScenarioResult(
                passed=False,
                message=verdict.message,
                elapsed_seconds=verdict.elapsed_seconds,
                condition_statuses=statuses,
                failure=_failure(
                    _status_label("fail", i, condition),
                    scenario.fail_category(i),
                    verdict.elapsed_seconds,
                    verdict.message,
                    statuses,
                ),
            )
    # The run's own outcome stands; its statuses now hold the judgements.
    result.condition_statuses = [
        s for s in result.condition_statuses if s.label not in judged_labels
    ] + [s for s in statuses if s.label in judged_labels]
    failure = result.failure
    if failure is not None:
        also = failure.also_triggered
        # In registration order, as _failure() lists them (the Failure
        # docstring), not the metrics after the live ones (#2590); a label is
        # listed once, and one the statuses do not name is kept, last.
        held = set(also)
        ordered: list[str] = []
        for s in statuses:
            if s.label == failure.condition or s.label in ordered:
                continue
            if s.label in held or (s.label in judged_labels and s.satisfied):
                ordered.append(s.label)
        for label in also:
            if label not in ordered:
                ordered.append(label)
        also.clear()
        also.extend(ordered)
    return result


def _traffic_record(backend: TrafficBackend, scenario_name: str) -> Optional[Any]:
    """What drove the run's traffic, as the result records it: the backend's
    :meth:`~TrafficBackend.describe`, with how many vehicles it simulated at
    each level when the run ended (:meth:`~TrafficBackend.fidelity_census`).

    Read before the backend closes, which forgets both.  ``None`` when the
    backend cannot say: a record must not end a run.  Dicts of mixed value
    types: :func:`_write_result` writes a number that is not finite as
    ``null`` and leaves out a record holding a value JSON cannot (#3481).
    """
    try:
        record = dict(backend.describe())
        census = backend.fidelity_census()
    except Exception:  # noqa: BLE001 - a third party's backend
        logger.warning(
            "[%s] Could not read what drove the traffic", scenario_name, exc_info=True
        )
        return None
    if census:
        record["fidelity"] = dict(census)
        logger.info("[%s] Traffic at the end: %s", scenario_name, census)
    return record


def _follow_weather_rules(scenario: "BaseScenario") -> None:
    """Follow the weather rules *scenario* was built with from now on: its
    ``environment.rules`` (:attr:`BaseScenario._weather_rules_default` and
    ``_weather_rules_vehicles``), or the default rules when it names none.

    Called at the start of every run, with the other per-run resets: building
    a scenario follows its rules, and a batch builds every case before any
    runs, so a run must not inherit the rules of the last case built (#1936)
    -- not its grip, its visibility, nor the ``rules`` its coverage file
    records.  :func:`~.weather_rules.use_weather_rules` reads rule files with
    openodd (a Rust extension) and takes ``environment.rules`` as
    ``Mapping[str, Any]``.

    Raises:
        RulesError: When a rule file can no longer be read, or its rules are
            not well formed.
    """
    from .weather_rules import use_weather_rules  # noqa: PLC0415

    use_weather_rules(
        {
            "default": scenario._weather_rules_default,
            "vehicles": dict(scenario._weather_rules_vehicles),
        }
    )


def _write_result(
    json_path: Path,
    output_dir: Path,
    file_stem: str,
    scenario: "BaseScenario",
    result: ScenarioResult,
    traffic: Optional[Any] = None,
) -> None:
    """Write *result* to *json_path*, with the environment the run had.

    What it ran with: the lock and the environment beside the result, and
    their summary (with the environment's id) in it, and what drove the
    traffic (*traffic*, :func:`_traffic_record`).  It merges values of mixed
    types (the traffic record, ``Any``, and :mod:`.environment`'s record:
    platform, importlib.metadata) into the result document.

    The document is strict JSON, as the result's own
    (:meth:`~.conditions.ScenarioResult.to_json`): a number of the traffic
    record that is not finite is ``null``
    (:func:`~.json_finite.finite_json`), and a record holding a value JSON
    cannot (a plugin backend's ``Path``, a record that holds itself) is left
    out with a warning, as one
    :func:`_traffic_record` cannot read is, rather than cost the run its
    result (#3481).
    """
    import json  # noqa: PLC0415

    from .atomic_file import write_text_atomically  # noqa: PLC0415
    from .environment import write as write_environment  # noqa: PLC0415
    from .json_finite import finite_json  # noqa: PLC0415

    environment = write_environment(output_dir, file_stem, scenario)
    data = json.loads(result.to_json())
    if environment is not None:
        data["environment"] = environment
    if traffic is not None:
        try:
            # Inside: a record that refers to itself raises RecursionError
            # here, and is left out as any other JSON cannot hold.
            traffic = finite_json(traffic)
            json.dumps(traffic, allow_nan=False)
        except (TypeError, ValueError, RecursionError) as exc:
            logger.warning(
                "[%s] Leaving out what drove the traffic: JSON cannot hold it (%s)",
                file_stem,
                exc,
            )
        else:
            data["traffic"] = traffic
    # In one rename: a viewer polling a running sweep never reads it half
    # written, and a run killed while writing it leaves none (#1956).  Every
    # member is finite already (the result's own JSON, the environment's
    # strings, the traffic record checked above); finite_json keeps it so.
    write_text_atomically(json_path, json.dumps(finite_json(data), indent=2))


def _write_gate_record(
    output_dir: Path,
    file_stem: str,
    scenario: "BaseScenario",
    result: ScenarioResult,
    *,
    result_follows: bool = False,
) -> None:
    """Write ``{file_stem}_gate.json``: what a run of a logical scenario with a
    gate leaves for it (``docs/gate.md``), when the scenario has one to give.

    *result_follows* says the run's result (``{file_stem}_result.json``) is
    written right after the record, so the record names it although it is
    not there yet: the runner writes the record first, so that a result on
    disk means the record is too (#1840).

    A scenario gives one with a ``gate_record(result, file_stem)`` method
    (:meth:`~autoware_carla_scenario.declarative.DeclarativeScenario.gate_record`)
    returning a :class:`~autoware_carla_scenario.gate.record.GateRecord` or
    ``None``.  Best effort, as the coverage file: a record that cannot be made
    or written is logged, and the run's result stands.  The check leaves it
    out: the scenario's method is found with ``getattr()``, and the record is
    written as JSON of mixed value types.
    """
    make = getattr(scenario, "gate_record", None)
    if not callable(make):
        return
    from .gate.record import GATE_RECORD_SUFFIX, write_gate_record  # noqa: PLC0415
    from .rerun import TRAJECTORY_SUFFIX  # noqa: PLC0415

    path = output_dir / f"{file_stem}{GATE_RECORD_SUFFIX}"
    try:
        record = make(result, file_stem)
        if record is None:
            return
        # The outputs the run wrote beside it, by role: what the gate reads
        # (the coverage file) is named only when it is there.
        for role, suffix in (
            ("result", RESULT_SUFFIX),
            ("coverage", COVERAGE_SUFFIX),
            ("trajectory", TRAJECTORY_SUFFIX),
        ):
            if (role == "result" and result_follows) or (
                output_dir / f"{file_stem}{suffix}"
            ).exists():
                record.files[role] = f"{file_stem}{suffix}"
        write_gate_record(path, record)
    except Exception:  # noqa: BLE001 - the run's result matters more than this
        logger.warning("could not write the gate record %s", path, exc_info=True)
        return
    logger.info("Gate record written to: %s", path)


def _effect_measures(scenario: BaseScenario, case: Optional[OddCase]) -> Dict[str, str]:
    """The effects *case* drew that *scenario* measures (quantity -> measure
    key, :attr:`BaseScenario._effect_measures`); none for a run no sweep drew."""
    if case is None:
        return {}
    drawn = case[0].quantities
    return {q: k for q, k in scenario._effect_measures.items() if q in drawn}


def _record_run(
    coverage: CoverageCollector,
    case: Optional[OddCase],
    result: ScenarioResult,
    weight: Optional[float] = None,
) -> None:
    """Record in *coverage* the case the run ran, if it was drawn from the ODD,
    and its outcome: what the merged report assesses the flakiness of and a
    later sweep's flaky search learns from, with openodd's collector (a Rust
    extension).

    A failed run also records when it failed -- ``result.elapsed_seconds``,
    on the simulated clock the collector was started and ticked on -- so the
    report can say which ODD cell the ego was in. Every run records its
    environment's id (what ``{stem}_requirements.lock`` pins, the id its
    header and the result carry): the report never pools runs of different
    environments, where a regression would read as flakiness.

    An importance-sampled run also records its likelihood ratio, *weight*
    (:attr:`BaseScenario.outcome_weight`), from which the merged report
    estimates the naturalistic failure rate (openodd's weighted outcomes).
    """
    from .environment import capture  # noqa: PLC0415

    if case is not None:
        coverage.record_case(*case)
    if result.invalid is not None:
        # The run did not test its scenario: it is neither a pass nor a
        # failure, so it records no outcome, and no failure rate counts it.
        return
    try:
        environment: Optional[str] = capture().id
    except Exception:  # noqa: BLE001 - a run's outcome matters more than this
        logger.warning("could not read the run's environment", exc_info=True)
        environment = None
    coverage.record_outcome(
        result.passed,
        failed_at=None if result.passed else result.elapsed_seconds,
        environment=environment,
        weight=weight,
    )


def _run_file_stem(output_dir: Path, scenario_name: str) -> str:
    """The stem a run's files are named by: *scenario_name*, or
    ``{scenario_name}-N`` once an earlier run in *output_dir* has taken it.

    A batch can run one scenario class more than once -- two configs of it, or
    the cases of a sweep -- and each run keeps a result, trajectory, recording
    and coverage file of its own, all under one stem.  A stem is taken while
    any output of a run (``run_outputs``) exists under it.
    """
    stem = scenario_name
    counter = 1
    while run_outputs_exist(output_dir, stem):
        stem = f"{scenario_name}-{counter}"
        counter += 1
    return stem


def _kept_by_role(actor: "carla.Actor", keep_role_names: "frozenset[str]") -> bool:
    """Whether *actor*'s role name, as :func:`canonical_role_name` reads it,
    is one of *keep_role_names*, read the same way: an ego spawned as ``ego``
    or ``hero`` for CARLA's native Autoware interface is kept as ``"Ego"``,
    and a keep set naming the ego ``ego`` or ``hero`` keeps it too (#2046)."""
    attributes = actor.attributes
    if "role_name" not in attributes:
        return False
    role = canonical_role_name(attributes["role_name"])
    for kept in keep_role_names:
        if canonical_role_name(kept) == role:
            return True
    return False


def _destroy_all_dynamic_actors(
    world: "carla.World",
    scenario_name: str,
    keep_role_names: "frozenset[str]" = frozenset[str](),
) -> None:
    """Destroy the vehicles, walkers and sensors in the world for a clean state.

    *keep_role_names* spares actors this scenario does not own -- an ego spawned
    by an ``autoware_carla_interface`` node, say, which the scenario only
    attaches to. Their sensors are spared with them: destroying those would
    leave the owner driving blind.

    Walkers are swept with the vehicles rather than left alone.  A queue runs
    several scenarios against one world, and a pedestrian left standing from
    the last one is a pedestrian the next one did not put there.  The
    ``keep`` set is matched on vehicles only, because everything spared is an
    externally owned ego.

    Each walker AI controller is stopped first, and everything is destroyed
    in the soft reset's order (:func:`~autoware_carla_scenario.world_reset.ready_to_destroy`):
    sensors and controllers before the walkers and vehicles they are on.
    """
    actors = world.get_actors()
    kept_ids = {
        actor.id
        for actor in actors.filter("vehicle.*")
        if _kept_by_role(actor, keep_role_names)
    }
    doomed: list[carla.Actor] = []
    for actor in [
        *actors.filter("vehicle.*"),
        *actors.filter("walker.*"),
        *actors.filter("controller.*"),
        *actors.filter("sensor.*"),
    ]:
        if actor.id in kept_ids:
            continue
        try:
            parent = actor.parent
        except AttributeError:
            parent = None
        if parent is not None and parent.id in kept_ids:
            continue
        doomed.append(actor)
    destroyed = 0
    for actor in ready_to_destroy(doomed):
        try:
            actor.destroy()
            destroyed += 1
        except RuntimeError:
            pass
    if destroyed:
        world.tick()
        logger.info("[%s] Destroyed %d leftover actor(s)", scenario_name, destroyed)


def _destroy_leftovers_before_reload(world: "carla.World", scenario_name: str) -> None:
    """Destroy what a run left in *world* through the server, before a map
    reload would remove it.

    The reload removes these actors too, but it does not release a sensor
    that is still listening. Its stream stays open in the server and in the
    client and keeps waking both of them. A ``CollisionCondition`` used to
    leave such a sensor in every run, because nothing destroyed it. Every case
    then added thousands of context switches per tick to each process, and
    after a few cases the tick loop was a fifth slower (#290). Destroying the
    actors through the server first releases the server's end of the stream.
    The video's replay used to do that before every reload, as a side effect,
    which hid the leak.

    Only the server's end: the handles taken here from ``world.get_actors()``
    never listened, and LibCarla unsubscribes a sensor's stream on the client
    only through the handle that listened. That is why the run's own cleanup
    closes its conditions first (``BaseScenario.close_conditions``), which
    stops and destroys their sensors through their own handles; what is
    destroyed here is what nothing of the run owned (#371).

    Everything goes, an attached ego included, because the reload would
    remove it anyway. A failure is logged, and the reload still runs.
    """
    try:
        _destroy_all_dynamic_actors(world, scenario_name)
    except Exception:  # noqa: BLE001 - the reload must still happen
        logger.warning(
            "[%s] Destroying the run's actors before the reload failed",
            scenario_name,
            exc_info=True,
        )


def _ego_markers(ego: "EgoVehicle") -> Optional[DebugMarkers]:
    """What *ego* shows on the tick the world has just ticked to (its plan),
    for the trajectory log; None when the entity fails to say."""
    try:
        return ego.debug_markers()
    except Exception:  # noqa: BLE001 - must never fail the run
        return None


def _ego_route(ego: "EgoVehicle") -> Optional[EgoRoute]:
    """The route *ego* drives to its goal on the tick the world has just
    ticked to, for the trajectory log; None when it has none or fails to say."""
    try:
        return ego.mission_route()
    except Exception:  # noqa: BLE001 - must never fail the run
        return None


def _ego_control(ego: "EgoVehicle") -> Optional["ControlOutput"]:
    """The current driver target for the trajectory log, when available."""
    try:
        return ego.debug_control_output()
    except Exception:  # noqa: BLE001 - must never fail the run
        return None


class _ScenarioClock:
    """The run's clock: simulated seconds since it began.

    A scenario is measured on the world's clock and on nothing else.  The world
    advances by ``fixed_delta_seconds`` per tick and the loop steps it as fast
    as the slowest client allows, so how much simulated time fits into a second
    of real time is a property of the machine.  A duration read off the wall
    clock would make the same scenario fire its triggers in different places on
    a fast host and a slow one, which is the determinism that synchronous mode
    exists to provide.

    That holds for the runner's own timeout as much as for a condition an
    author wrote: a scenario that is given sixty seconds is given sixty of its
    own.  The wall-clock protection a run needs against a *stuck* simulator
    lives where it belongs -- the CARLA client's RPC timeout, which raises when
    ``world.tick()`` stops returning, and the sweeper's ``job_timeout_seconds``,
    which bounds a whole job.

    It starts when the clock is built, which is after the ego is ready: an
    entity that needs an autonomy stack to come up would otherwise spend most
    of the scenario's timeout booting.  Simulation time does advance during
    that wait, which is why the start is measured rather than assumed to be
    zero.

    Args:
        world: The CARLA world whose simulated time is read.
    """

    _world: carla.World
    _simulated_start: float

    def __init__(self, world: "carla.World") -> None:
        self._world = world
        self._simulated_start = self._simulated_now()

    def _simulated_now(self) -> float:
        return float(self._world.get_snapshot().timestamp.elapsed_seconds)

    @property
    def simulated(self) -> float:
        """Simulated seconds since the run began."""
        return self._simulated_now() - self._simulated_start


#: The slowest ``max_tick_rate_hz`` a runner takes: one tick every 1e9 s
#: (about 32 years).  The pacing sleeps out the interval with time.sleep(),
#: which raises for a deadline past the monotonic clock's 64-bit nanoseconds
#: (about 9.2e9 s on Linux) -- an OverflowError at the second tick, after the
#: ego has spawned, for a rate below about 1.1e-10 Hz.
MIN_TICK_RATE_HZ: float = 1e-9

#: The CARLA client's timeout (s) for a call to the server.  Loading a town on
#: CARLA 0.10 (UE5) takes ~25 s, so a 10 s timeout fails the load with a bare
#: 'std::exception'.
_CLIENT_TIMEOUT_S: float = 60.0

#: The client's timeout (s) for the rest of a run's teardown once its server
#: was found gone (:meth:`ScenarioRunner._server_gone`, #3459): each call the
#: teardown still makes -- a sensor, an actor, the ego's own teardown -- would
#: otherwise wait out :data:`_CLIENT_TIMEOUT_S` before the queue restarts the
#: server.  As long as the ping that found it gone.
_DEAD_SERVER_TIMEOUT_S: float = 2.0


def check_max_tick_rate(rate: Optional[float]) -> Optional[float]:
    """*rate* as ``max_tick_rate_hz``, checked: a finite number, and a positive
    one at least :data:`MIN_TICK_RATE_HZ`, whose interval time.sleep() can
    wait out.

    *None*, as a rate of 0 or less, leaves the run uncapped, as before.  A
    bool (``True`` is no 1 Hz cap), a string or anything else that is not a
    number is refused as
    :func:`~autoware_carla_scenario.number_settings.number_setting` refuses
    it, and so are a NaN and an infinity, which used to run uncapped (#3660),
    as ``server.max_tick_rate_hz`` refuses them.

    Returns:
        *None*, or *rate* as a ``float``.

    Raises:
        ValueError: naming the key.
    """
    if rate is None:
        return None
    number = finite_number_setting("max_tick_rate_hz", rate)
    if 0.0 < number < MIN_TICK_RATE_HZ:
        raise ValueError(
            f"max_tick_rate_hz must be at least 1e-9 Hz (one tick every 1e9 s), "
            f"got {shown(rate)}"
        )
    return number


class ScenarioRunner:
    """Orchestrates scenario execution: map loading, tick loop, and recording.

    A single instance can run multiple scenarios sequentially. Each call to
    :meth:`run_scenario` spawns/destroys the ego vehicle and saves a recording.

    Example::

        with CarlaServerManager() as server:
            runner = ScenarioRunner(server)
            runner.load_map_by_name("Town10HD_Opt")
            result = runner.run_scenario(MyScenario(ego_config))
            assert result.passed
    """

    odd: OddDefinition
    timeout_seconds: float
    output_dir: Path
    _tm_port: int
    _min_tick_interval: float
    _next_tick_at: float
    _traffic_backend: TrafficBackend
    _xodr_path: Optional[Path]
    #: The server the runner was given, which a run asks whether it is still
    #: there once a call to it failed (#3459).
    _server: CarlaServerManager
    #: Whether the current run found its server gone (#3459): the rest of its
    #: teardown waits at most _DEAD_SERVER_TIMEOUT_S on each call to it, and
    #: makes no call that only the server needed.
    _server_lost: bool
    _client: carla.Client
    _world: Optional[carla.World]
    #: The map the runs are for: the one load_map_by_name() last loaded (its
    #: short name), or "" when this runner loaded none.
    _batch_map: str
    #: The OpenDRIVE load_map_by_overwriting_xodr() installed for it, if any.
    _batch_xodr: Optional[Path]
    #: The episode this runner last loaded _batch_map into, if it knows it.
    _batch_episode: Optional[int]
    #: The world's settings as the first run found them, before it made the
    #: world synchronous: what restore_world() puts back (#2067).  None
    #: until a run has begun.
    _settings_before_runs: Optional[carla.WorldSettings]
    #: How the world is reset between runs: RESET_RELOAD or RESET_SOFT.
    _world_reset: str
    #: With RESET_SOFT, load the map instead on every this many-th reset (0:
    #: only when a soft reset cannot be done).
    _reload_every: int
    #: Soft resets since the map was last loaded.
    _soft_resets: int
    #: What a soft reset puts the world back to, read when the map was last
    #: loaded; None when there is none to soft-reset to (RESET_RELOAD, or the
    #: map was not loaded by this runner yet).
    _baseline: Optional[WorldBaseline]
    #: The map the runs are on, as the trajectory log's ``map`` record names
    #: it: where it came from (``map.directory``, else ``map.source``), the
    #: Lanelet2 file read, and the projection the config overrode its own
    #: with.  The queue sets them.
    map_source: Optional[str]
    lanelet2_path: Optional[Path]
    projector_type: Optional[str]
    #: What converts each run's trajectory log into a Rerun recording once
    #: the log is closed (``rerun.enabled``), or None for no recording.  The
    #: queue sets it.
    rerun: Optional[RerunConverter]
    #: The Rerun recording the last :meth:`run_scenario` handed its trajectory
    #: log over to be converted into (what :meth:`.RerunConverter.submit`
    #: returned), or None for none: set whether the run returned or raised,
    #: so that a queue can name the recording of a run that raised in the
    #: errored result it records for it (#2843).
    last_rerun_recording: Optional[str]
    #: What writes each run as a T4 dataset, with sensors of its own on the
    #: ego (``t4.enabled``), or None for no dataset.  The queue sets it.
    t4: Optional[T4Recorder]
    #: What writes each run's trajectory log as a T4Scene once the log is
    #: closed (``t4scene.enabled``), or None for none.  The queue sets it.
    t4scene: Optional[T4SceneExporter]
    #: What starts the backends a run's actions need (``@need_prepare``) that
    #: the queue did not start before it, or None.  The queue sets it.
    preparer: Optional["BackendPreparer"]

    def __init__(
        self,
        server: CarlaServerManager,
        host: str = "localhost",
        port: int = 2000,
        tm_port: int = DEFAULT_TM_PORT,
        timeout_seconds: float = 60.0,
        output_dir: Path = Path("scenario_outputs"),
        max_tick_rate_hz: Optional[float] = None,
        traffic_backend: Optional[TrafficBackend] = None,
        odd: Optional[OddDefinition] = None,
        world_reset: str = RESET_RELOAD,
        reload_every: int = 0,
        fixed_delta_seconds: float = FIXED_DELTA_SECONDS,
    ) -> None:
        """Initialize the scenario runner.

        Args:
            server: An already-started (or context-managed) server manager.
            host: CARLA server hostname.
            port: CARLA server RPC port.
            tm_port: CARLA TrafficManager port.
            timeout_seconds: Default ``TimeoutCondition`` registered on every
                scenario none of whose registered conditions (pass or fail)
                already bounds the run, in **simulated** seconds -- the same clock every other
                duration is on, so a scenario given sixty seconds is given
                sixty of its own however fast the host runs.  A scenario with
                its own bound (a timeout, or an elapsed-time pass) keeps it,
                longer or shorter than this one, and
                this one does not apply to it (see
                ``_register_default_timeout`` for what counts).
            output_dir: Directory where each run's outputs are saved, CARLA's
                recorder log among them.  A relative one is taken from this
                process's working directory; the recorder is handed it
                made absolute (symlinks kept), since the CARLA server would
                take a relative path from its own.
            max_tick_rate_hz: Upper bound on how fast the tick loop steps the
                world, or *None* to step as fast as the server allows.  Slow
                that down to the rate of the slowest client reading the
                simulation: a client that cannot service every tick sees the
                world jump, not step.  The rate is a finite number, and a
                positive one is at least :data:`MIN_TICK_RATE_HZ`
                (:func:`check_max_tick_rate`).
            traffic_backend: What drives the vehicles the scenario did not
                author.  *None* selects CARLA's TrafficManager on *tm_port*,
                which is what every scenario written before the backend seam
                existed expects.
            odd: The ODD every run is measured against: its attributes are
                the ODD coverage, its modules say which ticks were outside it
                (docs/odd.md).  *None* selects the built-in ``default`` ODD.
            world_reset: How :meth:`reset_world` resets the world between
                runs.  ``"reload"`` (the default) loads the map again.
                ``"soft"`` keeps the loaded map and destroys what the run
                spawned, restoring the weather, the episode settings, the
                traffic lights and the spectator as they were when the map
                was loaded (:func:`~autoware_carla_scenario.world_reset.soft_reset_world`);
                the map is loaded instead when the world is not that one any
                more, or the soft reset fails or finds anything left over
                (docs/usage.md, "Resetting the world between cases").
            reload_every: With ``world_reset="soft"``, load the map instead of
                a soft reset on every *reload_every*-th reset; 0 (the default)
                only when a soft reset cannot be done.

        Raises:
            ValueError: *world_reset* is not ``"reload"`` or ``"soft"``, or
                *reload_every* is no whole number (a bool included) or is
                negative, or *timeout_seconds* is not positive and finite,
                or *max_tick_rate_hz* is not a finite number, or is positive
                but below :data:`MIN_TICK_RATE_HZ`.
        """
        check_world_reset(world_reset, reload_every)
        # Refused now, not once a run has set the world up and spawned the
        # ego, where the default timeout is registered (#2287).
        check_run_timeout(timeout_seconds, key="timeout_seconds")
        # Refused now, not as an OverflowError at the second tick (time.sleep).
        max_tick_rate_hz = check_max_tick_rate(max_tick_rate_hz)
        tick_multiple(fixed_delta_seconds, "server.fixed_delta_seconds", 1e-6)
        self._fixed_delta_seconds = fixed_delta_seconds
        self._world_reset = world_reset
        self._reload_every = reload_every
        self._soft_resets = 0
        self._baseline = None
        self.map_source = None
        self.lanelet2_path = None
        self.projector_type = None
        self.rerun = None
        self.last_rerun_recording = None
        self.t4 = None
        self.t4scene = None
        self.preparer = None
        self.odd = resolve_odd(odd)
        self.timeout_seconds = timeout_seconds
        self.output_dir = output_dir
        self._tm_port = tm_port
        self._min_tick_interval = (
            1.0 / max_tick_rate_hz
            if max_tick_rate_hz is not None and max_tick_rate_hz > 0.0
            else 0.0
        )
        self._next_tick_at = 0.0
        # `is not None` rather than truthiness: a backend is a third party's
        # object and may define __bool__ or __len__ (no vehicles yet, say), and
        # one that was explicitly passed must drive the run whatever it reports.
        if traffic_backend is not None:
            self._traffic_backend = traffic_backend
        else:
            self._traffic_backend = TrafficManagerBackend(
                TrafficManagerBackendConfig(port=tm_port)
            )
        self._xodr_path = None

        self._server = server
        self._server_lost = False
        self._client = carla.Client(host, port)
        self._client.set_timeout(_CLIENT_TIMEOUT_S)
        self._world = None
        self._batch_map = ""
        self._batch_xodr = None
        self._batch_episode = None
        self._settings_before_runs = None

    @property
    def traffic_backend(self) -> TrafficBackend:
        """Return what drives this runner's traffic."""
        return self._traffic_backend

    @property
    def _backend_tm_port(self) -> int:
        """Return the TrafficManager port in play, as the backend sees it.

        The port belongs to the backend, and the ``tm_port`` this runner was
        constructed with only builds the default one.  Reading it back keeps
        :meth:`BaseScenario.set_client` -- which hands a scenario the client it
        spawns actors with, and the port its own compatibility surface exposes
        as ``scenario.tm_port`` -- naming the same TrafficManager the run's
        traffic is actually on, rather than a second value nothing reconciles.

        Entities are not given a port at all: the runner injects the backend
        into them, and the backend knows its own port.
        """
        if hasattr(self._traffic_backend, "port"):
            # A backend with a TrafficManager has one; TrafficBackend does not say.
            return int(cast(Any, self._traffic_backend).port)
        return self._tm_port

    @property
    def xodr_path(self) -> Optional[Path]:
        """Return the OpenDRIVE of the world in play, when one is known.

        A backend that derives its own road network from the map -- a traffic
        simulator with its own network format -- reads it from
        :class:`~autoware_carla_scenario.traffic.base.TrafficContext`.
        """
        return self._xodr_path

    @xodr_path.setter
    def xodr_path(self, path: Optional[Path]) -> None:
        """Tell the runner which OpenDRIVE the loaded world is running.

        Set by :meth:`load_map_by_overwriting_xodr` for a map this runner
        installs, and by :class:`~autoware_carla_scenario.ScenarioQueue` for one
        whose roads CARLA already ships -- the queue is where that file is
        resolved (or captured from the server) for the MapManager anyway.
        """
        self._xodr_path = path

    # ------------------------------------------------------------------
    # Tick pacing
    # ------------------------------------------------------------------

    def _pace_tick(self) -> None:
        """Sleep until the next tick is due under ``max_tick_rate_hz``.

        No-op when the rate is uncapped.  The next tick is due one interval
        after this one went out: a tick that overruns its slot is not caught
        up on, so it pushes every later tick back with it (at 10 Hz, a third
        tick taking 0.25 s gives ticks at 0, 0.1, 0.2, 0.45, 0.55 s).  The cap
        bounds the rate; it does not keep a wall-clock schedule.
        """
        if self._min_tick_interval <= 0.0:
            return
        now = time.monotonic()
        if now < self._next_tick_at:
            time.sleep(self._next_tick_at - now)
            now = self._next_tick_at
        self._next_tick_at = now + self._min_tick_interval

    # ------------------------------------------------------------------
    # Ego readiness
    # ------------------------------------------------------------------

    @staticmethod
    def _hold_vehicles_still(world: "carla.World", spare: Collection[int] = ()) -> None:
        """Keep every vehicle stopped while the run is still being set up.

        See :func:`~autoware_carla_scenario.utils.vehicles.hold_vehicles_still`;
        the ego attach wait applies the same hold, so it lives there.
        """
        from .utils.vehicles import hold_vehicles_still  # noqa: PLC0415

        hold_vehicles_still(world, spare)

    @staticmethod
    def _release_vehicles(world: "carla.World") -> None:
        """Let go of the brakes the init phase held on."""
        from .utils.vehicles import release_vehicle  # noqa: PLC0415

        for actor in world.get_actors().filter("vehicle.*"):
            release_vehicle(actor)

    @staticmethod
    def _release_latched_vehicles(
        world: "carla.World", attempt: int, scenario_name: str
    ) -> None:
        """Release again the vehicles whose handbrake the release left on.

        See :func:`~autoware_carla_scenario.utils.vehicles.release_latched_vehicles`.
        """
        from .utils.vehicles import release_latched_vehicles  # noqa: PLC0415

        released = release_latched_vehicles(world, attempt)
        if released:
            logger.warning(
                "[%s] Handbrake still on after the release, released again: "
                "vehicle(s) %s",
                scenario_name,
                ", ".join(str(actor_id) for actor_id in released),
            )

    def _run_init(self, world: "carla.World", scenario: "BaseScenario") -> None:
        """Run the scenario's init actions, then tick once so the world shows them.

        A client reads an actor's state -- a light's ``is_frozen()`` and
        ``get_state()``, an actor's transform -- from the snapshot of the last
        tick, so what an init action changed reads as it was until the world
        ticks.  An ego started on the same tick would take the world as it was:
        the policy run-up (``warmup_s``) read every light the scenario had just
        frozen as running, froze it as its own, and thawed it on arrival, so
        CARLA's cycle took over lights the scenario holds red.  The tick holds
        every vehicle still, like the ones before it.
        """
        scenario.run_init(world)
        self._hold_vehicles_still(world)
        self._pace_tick()
        world.tick()

    def _warn_if_route_leaves_odd(
        self, scenario_name: str, scenario: "BaseScenario"
    ) -> None:
        """Warn when the ego's planned route leaves the ODD (docs/odd.md).

        The route is planned on the loaded Lanelet2 map from the spawn pose,
        through the waypoints, to the goal that ``setup()`` has settled.  A
        warning, never a failure: the run is what measures the ODD, and
        anything that keeps the route from being planned (no goal, no map, no
        path) is only logged at debug level.  An ODD with no modules rules
        nothing out, so it is not even planned.
        """
        try:
            if not self.odd.modules or scenario.goal_pose is None:
                return
            from .odd.route import plan_route_coverage  # noqa: PLC0415

            coverage = plan_route_coverage(self.odd, scenario)
        except Exception as error:  # noqa: BLE001 - must never fail the run
            logger.debug(
                "[%s] Planned route not checked against the ODD: %s",
                scenario_name,
                error,
            )
            return
        outside = coverage.outside()
        if outside:
            logger.warning(
                "[%s] The planned route leaves ODD %s: %.1f m of %.1f m on "
                "lanelets %s (modules: %s)",
                scenario_name,
                coverage.odd,
                coverage.outside_m,
                coverage.length_m,
                ", ".join(str(ll.lanelet_id) for ll in outside),
                ", ".join(sorted({m for ll in outside for m in ll.failing_modules})),
            )

    def _wait_for_ego(
        self,
        world: "carla.World",
        ego: "EgoVehicle",
        scenario_name: str,
    ) -> None:
        """Tick the world until the ego is ready to be judged.

        An entity backed by a whole autonomy stack is not ready when its actor
        appears: localization, routing and engagement come minutes later, and
        that stack only makes progress while simulation time advances -- so this
        waits by ticking, not by sleeping. Running the scenario's conditions
        during that time would judge a vehicle that has not been asked to move
        yet, and a condition already true at the initial pose (standing still,
        for one) would record a result before the run began.

        Returns as soon as the entity reports readiness, or when it gives up
        waiting: :meth:`run_scenario` then reads ``termination_requested`` and
        ends the run as a DRIVER failure, before the vehicles are released,
        traffic starts or any condition is checked.
        Entities that are ready with their actor (the default) return here
        immediately.
        """
        if ego.is_initialized:
            return
        logger.info("[%s] Waiting for the ego to be ready ...", scenario_name)
        waited_ticks = 0
        while not ego.is_initialized and not ego.termination_requested:
            self._hold_vehicles_still(world, ego.carried_actor_ids)
            self._pace_tick()
            world.tick()
            ego.on_tick(world, 0.0)
            waited_ticks += 1
        logger.info(
            "[%s] Ego %s after %d tick(s)",
            scenario_name,
            "is ready" if ego.is_initialized else "gave up waiting",
            waited_ticks,
        )

    # ------------------------------------------------------------------
    # Map loading
    # ------------------------------------------------------------------

    def load_map_by_overwriting_xodr(self, xodr_path: Path, map_name: str) -> None:
        """Load a built-in CARLA map after overwriting its internal ``.xodr`` file.

        The destination path is read from an environment variable derived from
        *map_name* by converting CamelCase to ``UPPER_SNAKE_CASE_PATH``
        (e.g. ``NishishinjukuMap`` → ``NISHISHINJUKU_MAP_PATH``).

        This allows using the full CARLA map assets (meshes, textures, etc.)
        while replacing only the road network definition.  The installed file
        stays overwritten after the run; its original is kept beside it as
        ``<file>.orig`` before the first overwrite, and copies derived from
        the installation are taken from that (``maps.opendrive.install_xodr``,
        #2446).

        Args:
            xodr_path: Path to the ``.xodr`` file that will overwrite the
                internal map file.
            map_name: Built-in CARLA map name (e.g. ``"NishishinjukuMap"``).
                Must exist in the server's available maps.

        Raises:
            RuntimeError: If the derived environment variable is not set.
            FileNotFoundError: If *xodr_path* does not exist.
        """
        self._overwrite_xodr_and_load(xodr_path, map_name, True)

    def _overwrite_xodr_and_load(
        self, xodr_path: Path, map_name: str, capture_baseline: bool
    ) -> None:
        """:meth:`load_map_by_overwriting_xodr`, capturing the soft reset's
        baseline only when *capture_baseline* (see :meth:`_load_map`)."""
        env_var = map_asset_env_var(map_name)
        dest = map_asset_path(map_name)
        if dest is None:
            raise RuntimeError(
                f"Environment variable '{env_var}' is not set. "
                f"Set it to the path of the internal .xodr file for map '{map_name}' "
                f"inside the CARLA installation, under the CarlaUnreal/Content "
                f"directory beside CarlaUnreal.sh (e.g. "
                f"~/.autoware_carla_scenario/bin/carla/CarlaUnreal/Content/Carla/Maps/"
                f"OpenDrive/{_short_map_name(map_name)}.xodr)."
            )
        # The installation's original kept once, replaced in one rename, and
        # left alone when it holds these bytes already (#2446).
        install_xodr(xodr_path, dest)
        self._xodr_path = xodr_path
        self._load_map(map_name, capture_baseline)
        # After _load_map(), which forgets any OpenDRIVE: the map is to
        # be loaded again the way it was here, installed file and all.
        self._batch_xodr = xodr_path

    def load_map_by_name(self, map_name: str) -> None:
        """Load a built-in CARLA map by name (e.g. ``"Town10HD_Opt"``).

        Available maps are checked before loading.  Both short names
        (``"Town10HD_Opt"``) and full asset paths (``"/Game/Carla/Maps/Town10HD_Opt"``)
        are accepted.

        Args:
            map_name: Name of the CARLA map asset.

        Raises:
            ValueError: If *map_name* is not found in the server's available
                maps, with the full list of valid names included in the message.
        """
        self._load_map(map_name, True)

    def _load_map(self, map_name: str, capture_baseline: bool) -> None:
        """:meth:`load_map_by_name`, capturing the soft reset's baseline only
        when *capture_baseline*: :meth:`_reload_world` captures it itself,
        after ticking the loaded world, and would throw this one away
        (#2200)."""
        available: list[str] = self._client.get_available_maps()

        # Accept either a full asset path or the short name (last path segment).
        def _matches(candidate: str) -> bool:
            return candidate == map_name or candidate.split("/")[-1] == map_name

        if not any(_matches(m) for m in available):
            short_names = sorted(m.split("/")[-1] for m in available)
            raise ValueError(
                f"Map {map_name!r} is not available on the CARLA server. "
                f"Available maps: {short_names}"
            )

        loaded = self._client.load_world(map_name)
        self._world = loaded
        # The map the runs are for, to reset the world to -- not whatever map
        # the server happens to run then (see _world_for_next_run).
        self._batch_map = short_map_name(map_name)
        self._batch_xodr = None
        self._batch_episode = episode_of(loaded)
        if capture_baseline:
            self._baseline = self._capture_baseline(loaded, map_name)

    def _load_batch_map(self, capture_baseline: bool = True) -> None:
        """Load the runs' map again, the way it was loaded first, capturing
        the soft reset's baseline only when *capture_baseline*."""
        if self._batch_xodr is not None:
            xodr: Path = self._batch_xodr
            self._overwrite_xodr_and_load(xodr, self._batch_map, capture_baseline)
        else:
            self._load_map(self._batch_map, capture_baseline)

    def _world_for_next_run(self, scenario_name: str) -> "carla.World":
        """Return the world the next run sets up on, loading the runs' map if
        the server has gone over to another.

        The server is shared: another client loading a world of its own on it
        replaces this runner's (the ego vanishes, the clock restarts), and a
        scenario set up on that map would snap its poses against roads it was
        not written for -- or, had it reloaded this very map, among its
        actors, settings and weather.  Every load starts a new episode, so the
        episode id -- which the client holds, and costs nothing to read --
        says whether anyone loaded a world since this runner last did; then
        the batch's map is loaded again, OpenDRIVE and all, whatever map the
        server runs.

        The id is the one the client last heard of on its tick stream: a load
        the stream has not told it about yet goes unseen, the run fails on the
        foreign world, and its retry sees the new episode.

        A runner that loaded no map itself runs on whatever world there is,
        as it always has.
        """
        if not self._batch_map:
            if self._world is None:
                self._world = self._client.get_world()
            held: "carla.World" = self._world
            return held
        world = self._client.get_world()
        episode = episode_of(world)
        if same_episode(episode, self._batch_episode):
            self._world = world
            return world
        logger.warning(
            "[%s] The CARLA world is not the one these runs loaded (another "
            "client loaded a world on this server, or a reset failed): "
            "loading %r again",
            scenario_name,
            self._batch_map,
        )
        self._load_batch_map()
        reloaded = self._client.get_world()
        self._world = reloaded
        return reloaded

    # ------------------------------------------------------------------
    # Scenario execution
    # ------------------------------------------------------------------

    @property
    def world_reset(self) -> str:
        """How :meth:`reset_world` resets the world: ``"reload"`` or ``"soft"``."""
        return self._world_reset

    def _capture_baseline(
        self, world: "carla.World", scenario_name: str
    ) -> Optional[WorldBaseline]:
        """What a soft reset of *world*, freshly loaded, puts back; None when
        the runner reloads, or the world cannot be read (the next reset then
        loads the map)."""
        self._soft_resets = 0
        if self._world_reset != RESET_SOFT:
            return None
        try:
            return capture_baseline(world)
        except Exception:  # noqa: BLE001 - the next reset reloads instead
            logger.warning(
                "[%s] Reading the world for a soft reset failed: the next "
                "reset loads the map",
                scenario_name,
                exc_info=True,
            )
            return None

    def _soft_reset(self, scenario_name: str) -> bool:
        """Reset the world without loading the map, if it can be done.

        Returns False -- the caller then loads the map -- when there is no
        baseline, a reload is due (*reload_every*), the episode the server
        runs, or the one the baseline was read in, is not known, the server
        runs another episode than the baseline's (another client loaded a
        world), a run switched the episode's street or building lights
        (which a soft reset cannot put back, #2849), or the soft reset raises
        or finds anything left over.
        """
        if self._baseline is None:
            logger.info(
                "[%s] No baseline to soft-reset to: loading the map", scenario_name
            )
            return False
        baseline: WorldBaseline = self._baseline
        if self._reload_every > 0 and self._soft_resets + 1 >= self._reload_every:
            logger.info(
                "[%s] Reload due (every %d resets): loading the map",
                scenario_name,
                self._reload_every,
            )
            return False
        try:
            world = self._client.get_world()
            episode = episode_of(world)
            if episode is None or baseline.episode is None:
                # Not another client's doing: the episode is not known, so
                # whether the world is the baseline's cannot be told (#2621).
                logger.warning(
                    "[%s] The CARLA world's episode could not be read, so the "
                    "soft reset cannot tell it is the one it knows: loading "
                    "the map",
                    scenario_name,
                )
                return False
            if not same_episode(episode, baseline.episode):
                logger.warning(
                    "[%s] The CARLA world is not the one the soft reset knows "
                    "(another client loaded a world on this server): loading "
                    "the map",
                    scenario_name,
                )
                return False
            if lights_switched(episode):
                logger.info(
                    "[%s] A run switched the street or building lights, which "
                    "a soft reset cannot put back: loading the map",
                    scenario_name,
                )
                return False
            soft_reset_world(self._client, world, baseline, scenario_name)
            self._world = world
        except Exception:  # noqa: BLE001 - the map is loaded instead
            logger.warning(
                "[%s] The soft reset failed: loading the map",
                scenario_name,
                exc_info=True,
            )
            return False
        self._soft_resets += 1
        return True

    def reset_world(self, scenario_name: str = "", *, strict: bool = False) -> None:
        """Reset the world, so the next scenario starts on a clean one.

        With ``world_reset="reload"`` (the default) the map is loaded again:
        the one :meth:`load_map_by_name` loaded, when this runner loaded one,
        and the server's current map otherwise.  With ``world_reset="soft"``
        the world is put back as it was loaded, without a load, when it can
        be (:meth:`_soft_reset`), and the map is loaded otherwise.

        A soft reset that fails falls back on the load.  A load that fails is
        logged, and the world may keep what the last run left in it (its
        weather, re-timed traffic lights, actors).  Then, with *strict*, the
        load's error is raised: a :class:`~autoware_carla_scenario.scenario_queue.ScenarioQueue`
        resets the world this way before each attempt, so that a world it
        could not reset is that attempt's failure (retried, or erroring the
        case) rather than the world the next case runs on (#2243).  Without
        it (the default; :meth:`restore_world`, and a run's own reset in
        :meth:`run_scenario`), nothing is raised.  Either way, the next reset
        loads the map, however the runner resets.
        """
        if self._world_reset == RESET_SOFT and self._soft_reset(scenario_name):
            return
        self._reload_world(scenario_name, strict)

    def restore_world(self, scenario_name: str = "") -> None:
        """Hand the world back to the server's other clients after the last run.

        For a server that outlives the runs (one already running, or given):
        nothing ticks a synchronous world once the runs are over, so viewers,
        a bridge or a manual tool would find it frozen, with the last run's
        actors in it.  In this order, each step best effort (a failure is
        logged, and the next step still runs; nothing is raised):

        1. :meth:`reset_world` -- a map reload, or a soft reset -- which
           destroys what the runs left (their NPCs, sensors, props) and puts
           the weather and traffic lights back;
        2. the world gets back the settings the first run found it with
           (asynchronous, with no fixed time step, unless it was not),
           whatever the reset left.

        No TrafficManager is touched: each run's traffic backend already shut
        its own down when the run closed it (``TrafficManagerBackend.close``),
        and ``client.get_trafficmanager()`` here would start a new one on that
        port -- or, for a run that used none (``NullTrafficBackend``), take
        over another client's on the default port -- only to shut it down.

        A runner that never ran a scenario changed nothing, and does nothing.
        """
        if self._settings_before_runs is None:
            return
        before: carla.WorldSettings = self._settings_before_runs
        try:
            self.reset_world(scenario_name)
        except Exception:
            logger.warning(
                "[%s] Resetting the world after the last run failed",
                scenario_name,
                exc_info=True,
            )
        try:
            world = self._client.get_world()
            world.apply_settings(before)
            self._world = world
            logger.info(
                "[%s] World settings restored (synchronous mode: %s)",
                scenario_name,
                before.synchronous_mode,
            )
        except Exception:
            logger.warning(
                "[%s] Restoring the world's settings failed",
                scenario_name,
                exc_info=True,
            )

    def _reload_world(self, scenario_name: str, strict: bool = False) -> None:
        """Load the map again (see :meth:`reset_world`); raise the load's
        error, once logged, when *strict*."""
        # Reload the world to guarantee a completely clean state (all
        # actors, sensors, physics state, settings and weather are reset).
        # This is more reliable than destroying actors individually, which
        # can fail with "failed to destroy actor" errors from the CARLA
        # server.  Flush any pending server-side operations (e.g. replayer
        # shutdown) before reloading.  The run's actors are still destroyed
        # first, on a best-effort basis: the reload alone leaves a listening
        # sensor's stream open (_destroy_leftovers_before_reload).
        try:
            world = self._client.get_world()
            world.tick()
            _destroy_leftovers_before_reload(world, scenario_name)
            if self._batch_map:
                # The runs' map, not the current one, and its OpenDRIVE
                # installed again: another client may have loaded a world (or
                # installed an OpenDRIVE) of its own on this server meanwhile.
                # No baseline yet: it is captured below, once the world has
                # ticked (#2200).
                self._load_batch_map(capture_baseline=False)
            else:
                reload_current_map(self._client)
            # After reload, get the fresh world and tick it once so that
            # CARLA fully initialises the new world state.
            fresh = self._client.get_world()
            fresh.tick()
            self._world = fresh
            self._batch_episode = episode_of(fresh)
            self._baseline = self._capture_baseline(fresh, scenario_name)
            logger.info("[%s] World reloaded and ticked", scenario_name)
        except Exception:
            # Whatever the world is now, it is not one to soft-reset to.
            self._baseline = None
            logger.warning(
                "[%s] Reloading the map failed — world may retain residual state",
                scenario_name,
                exc_info=True,
            )
            # Ensure self._world is refreshed even on failure so that the
            # next scenario does not operate on a stale world reference.
            try:
                self._world = self._client.get_world()
            except Exception:
                logger.warning(
                    "[%s] Failed to refresh world reference after reload failure",
                    scenario_name,
                    exc_info=True,
                )
            if strict:
                # The caller (a queue, before an attempt) must not run on
                # this world: the attempt fails, and the next one -- after a
                # restart, if the server is down -- resets it again.
                raise

    def run_scenario(
        self,
        scenario: BaseScenario,
        *,
        timeout_seconds: float | None = None,
        case: OddCase | None = None,
        reset_world: bool = True,
        file_stem: str | None = None,
    ) -> ScenarioResult:
        """Execute a single scenario from setup to teardown.

        Steps:
        1. Enable synchronous mode on the world
        2. Prepare the traffic backend (synchronous mode, seed, whatever it
           needs to start), before anything is spawned
        3. Call ``scenario.setup()``
        4. Spawn the ego vehicle
        5. Start the CARLA native recorder
        6. Bring the ego up (``on_scenario_start``) and wait until it is
           ready, release the vehicles' brakes, start the traffic backend and
           give the vehicles their initial speeds
        7. Register the default timeout fail condition, unless a registered
           condition already bounds the run (``_register_default_timeout``)
        8. Run the tick loop, then judge the run's metric conditions
        9. Destroy the ego vehicle, then stop the recorder
        10. Close the traffic backend and restore the world

        Args:
            scenario: The scenario to run.
            timeout_seconds: The default timeout for this scenario; the
                runner's ``timeout_seconds`` when ``None``.  Not registered
                when a condition the scenario's setup registers already
                bounds the run -- a ``TimeoutCondition``, or an
                ``ElapsedTimeCondition`` that holds from its duration on,
                bare or wrapped (see ``_register_default_timeout`` for what
                counts): such a scenario runs to its own limit, whatever is
                passed here.
            case: The case drawn from the ODD that the scenario runs, and the
                space it was drawn in: recorded in the coverage file with the
                run's outcome, so that the merged report can assess its
                flakiness and the next sweep's flaky search learn from it.
            reset_world: Reset the world at the end (:meth:`reset_world`: a
                map reload, or a soft reset), so the next scenario starts on a
                clean world -- also when the run raises, before the error
                propagates (best effort: a reset that fails is logged, and
                the run's error is the one raised); not on a
                ``KeyboardInterrupt``, which propagates at once.  A queue
                passes False and resets the world
                before the attempt that follows instead, so that a reset that
                raises is that attempt's failure, not this run's.
            file_stem: The stem the run's files are named by.  ``None`` (the
                default) names them by the scenario's class, numbered past the
                runs already in the output directory: ``CutInScenario``, then
                ``CutInScenario-1`` and so on.  A batch run by several processes
                (docs/slurm.md) gives each case the name it would have had.

        Returns:
            The outcome of the scenario execution.

        Raises:
            ValueError: If the scenario's ``random_seed`` is not a whole
                number from 0 to :data:`~autoware_carla_scenario.seed.MAX_SEED`
                (:func:`~autoware_carla_scenario.seed.check_seed`), or the
                timeout (*timeout_seconds*, or the runner's) is not positive
                and finite, before the world is touched.
        """
        # First: a run that raises before it hands a log over names none.
        self.last_rerun_recording = None
        if timeout_seconds is None:
            timeout_seconds = self.timeout_seconds
        scenario_name = type(scenario).__name__
        # Checked before the world is touched (autoware_carla_scenario.seed):
        # a scenario's random_seed may be assigned after it was built, and a
        # seed CARLA or SUMO refuses would otherwise raise once the world is
        # synchronous, outside the cleanup that puts it back.  The timeout
        # likewise: it is registered only after the ego is up (#2287).
        seed = check_seed("random_seed", scenario.random_seed)
        timeout_seconds = check_run_timeout(timeout_seconds, key="timeout_seconds")
        try:
            try:
                result = self._run_scenario(
                    scenario, scenario_name, seed, timeout_seconds, case, file_stem
                )
            finally:
                # On every way out of the run -- a step of its cleanup that
                # raised, a Ctrl-C among them -- not only at the cleanup's
                # end: a client left at the dead server's timeout would cut
                # every later call of this runner short (#3459).
                self._restore_client_timeout(scenario_name)
        except Exception:
            # The world the run left (synchronous, its NPCs, weather and frozen
            # lights) is put back on this path too, best effort: a reset that
            # fails is logged, and the run's own error is what propagates.  Not
            # on a KeyboardInterrupt, which is let through at once: a reset is
            # a map load, and the run's cleanup has already gone.  Nor on a
            # server the run found gone, which would hold the load for the
            # client's timeout and has no world left to reset (#3459).
            if reset_world and self._server_lost:
                logger.warning(
                    "[%s] The world is not reset: the CARLA server is gone",
                    scenario_name,
                )
            elif reset_world:
                self._reset_world_after_error(scenario_name)
            raise
        if reset_world and self._server_lost:
            # A run whose teardown found the server gone, its verdict decided
            # before (#3459).
            logger.warning(
                "[%s] The world is not reset: the CARLA server is gone",
                scenario_name,
            )
        elif reset_world:
            self.reset_world(scenario_name)
        else:
            logger.info("[%s] World left as it is (not reset here)", scenario_name)
        return result

    def _server_gone(self, scenario_name: str) -> bool:
        """After a call to the server failed: whether the server is gone,
        asked in a few seconds (:meth:`CarlaServerManager.is_alive`, whose
        ping waits 2 s) (#3459).  Called when the run raises, and when the
        ego's ``on_scenario_end`` or ``destroy`` raises in its teardown: a
        server that answers is asked again on each such failure, one found
        gone is not asked again in that run.

        A server found gone is so for the rest of the run
        (:attr:`_server_lost`), and the client's timeout is cut to
        :data:`_DEAD_SERVER_TIMEOUT_S` until the run ends
        (:meth:`_restore_client_timeout`): every step of
        the teardown still runs, each letting go of what it holds on this
        side (an entity forgets its actor before the call that destroys it,
        #3119; a sensor's stream is unsubscribed through its own handle), but
        a call to the server no longer waits out :data:`_CLIENT_TIMEOUT_S`.  A
        step that only the server needed (stopping its recorder, resetting
        its world) is not taken.  A server that answers is left as it is.
        """
        if self._server_lost:
            return True
        try:
            alive = bool(self._server.is_alive())
        except Exception:  # noqa: BLE001 - a check that fails finds nothing there
            alive = False
        if alive:
            return False
        self._server_lost = True
        logger.warning(
            "[%s] The CARLA server does not answer: the rest of the run's "
            "teardown waits at most %gs on each call to it",
            scenario_name,
            _DEAD_SERVER_TIMEOUT_S,
        )
        try:
            self._client.set_timeout(_DEAD_SERVER_TIMEOUT_S)
        except Exception:  # noqa: BLE001 - the teardown goes on all the same
            logger.warning(
                "[%s] Shortening the client's timeout failed",
                scenario_name,
                exc_info=True,
            )
        return True

    def _restore_client_timeout(self, scenario_name: str) -> None:
        """Give the client its own timeout (:data:`_CLIENT_TIMEOUT_S`) back
        after a run that found its server gone (:meth:`_server_gone`), for
        whatever this runner asks next: a server that only missed the ping
        answers it.  Nothing for a run that did not; a failure is logged."""
        if not self._server_lost:
            return
        try:
            self._client.set_timeout(_CLIENT_TIMEOUT_S)
        except Exception:  # noqa: BLE001 - the run's error matters more
            logger.warning(
                "[%s] Restoring the client's timeout failed",
                scenario_name,
                exc_info=True,
            )

    def _reset_world_after_error(self, scenario_name: str) -> None:
        """Reset the world after a run that raised (:meth:`reset_world`),
        logging a reset that raises too rather than letting it replace the
        run's error."""
        logger.info("[%s] Resetting the world after a run that raised", scenario_name)
        try:
            self.reset_world(scenario_name)
        except Exception:
            logger.warning(
                "[%s] Resetting the world after a run that raised failed",
                scenario_name,
                exc_info=True,
            )

    def _run_scenario(
        self,
        scenario: BaseScenario,
        scenario_name: str,
        seed: int,
        timeout_seconds: float,
        case: Optional[OddCase],
        file_stem: Optional[str],
    ) -> ScenarioResult:
        """:meth:`run_scenario` from setup to the result written, without the
        world reset at the end; *seed* is the scenario's, checked."""
        # The client's own timeout, should the last run have left it at the
        # dead server's (run_scenario restores it on its way out); then
        # whether this run finds its server gone: not yet.
        self._restore_client_timeout(scenario_name)
        self._server_lost = False
        world = self._world_for_next_run(scenario_name)
        if file_stem is None:
            file_stem = _run_file_stem(self.output_dir, scenario_name)

        # A batch runs several scenarios against one world, so the entities of
        # the previous one are cleared before this one registers its own -- an
        # entity from the last run still answering to "npc1" would be worse
        # than no entity at all.  So are the props a SpawnAction placed, and
        # the entry speeds and warm-up flag: the end of a run clears them too,
        # but a spawn card ticked outside any run (a test, a tool) holds a
        # speed for an actor id this run's world may reuse.
        clear_entities()
        # And the walkers a controller drove: a run that never reached its
        # cleanup left their controllers and targets behind, for an actor id
        # this run's world may reuse.  Forgotten only: the controllers are
        # actors, which the leftovers' sweep below destroys.
        forget_all()
        # What a scenario before carried out is not under way in this one.
        clear_adversities()
        clear_props()
        # The road users a ReplayTrafficAction brings in are numbered from
        # ``replay1`` in every run, as if it were the process's first: their
        # role names are their WOSAC object ids, which a scenario's rollouts
        # (its seeds, run in one batch) must share (#3331).
        forget_replay_roles()
        # And the signal controllers a DeclarativeScenario registered: a
        # Python scenario next would still find them by name (#1599), their
        # tick callbacks gone with the run.
        clear_signal_controllers()
        # And the arrows its signals lit: the next run's lights show none.
        clear_green_arrows()
        _set_warmup_done(False)
        _clear_entry_speeds()
        # An off-lanelet s the last run was warned about is warned about
        # again in this run's log.
        _clear_clamped_s_warnings()
        # And where the last run's ego had its base_link: this run's ego says
        # where its own is when its scenario starts.  Nor is its stack's
        # localization estimate this run's.
        clear_ego_base_link()
        clear_ego_localization()

        # The ego is built before the cleanup, not after it: an entity that
        # attaches to an actor someone else spawned has to be able to say so
        # before that actor would be destroyed.
        ego = scenario.create_ego()
        # Handed on as the vehicle it is (a typed local: the static check
        # upcasts there); anything else (a test double) goes through
        # register_entity, which keeps it as it always has.
        if isinstance(ego, EgoVehicle):
            driven: BackendDriven = ego
            register_vehicle_entity(EGO_ROLE_NAME, driven)
        else:
            register_entity(EGO_ROLE_NAME, ego)
        backend = self._traffic_backend
        ego.set_traffic_backend(backend)

        # Destroy any leftover actors from a previous scenario that may
        # have survived a failed map reload.  On a clean world this
        # is a no-op.
        _destroy_all_dynamic_actors(
            world,
            scenario_name,
            keep_role_names=(
                frozenset({str(EGO_ROLE_NAME)})
                if ego.attaches_to_existing_actor
                else frozenset[str]()
            ),
        )

        # Enable synchronous mode so we control the simulation tick rate.
        # The reset after the run (this method's, or the queue's before the
        # next attempt: a map reload, or a soft reset to the settings the map
        # was loaded with) puts the settings back.  The first run's are kept
        # all the same, for restore_world(): after the last run of a queue
        # on a server it does not stop, nothing resets the world (#2067).
        if self._settings_before_runs is None:
            self._settings_before_runs = world.get_settings()
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = self._fixed_delta_seconds
        world.apply_settings(settings)

        recording_started = False
        # The world frame the recording starts at, and how many frames of it
        # are the warm-up before the scenario's first tick.
        recording_start_frame = 0
        warmup_ticks = 0
        trajectory = TrajectoryRecorder(
            self.output_dir / f"{file_stem}{TRAJECTORY_SUFFIX}",
            self.map_source,
            self.lanelet2_path,
            self._xodr_path,
            self.projector_type,
            fixed_delta_seconds=self._fixed_delta_seconds,
        )
        tick_count = 0
        result: Optional[ScenarioResult] = None
        # Whether a pass or fail condition (a timeout among them) ended the
        # run on its last tick, which keeps that tick from a metric NG
        # (_merge_metric_verdicts); is_done() and an ego's termination do
        # not (#3440).
        ended_by_condition = False
        coverage: Optional[CoverageCollector] = None
        t4_recording: Optional[T4Recording] = None
        event_monitor: Optional["CollisionEventMonitor"] = None
        # The scenario time and world frame of the last tick, which the
        # contacts still under way when the run ends are ended at (-1: no
        # tick yet).
        last_elapsed = 0.0
        last_frame = -1
        # The log the Rerun converter takes once the result JSON is written.
        rerun_log: Optional[Path] = None
        # Whether this run's trajectory log was opened: one the recorder
        # gave up on mid-run (closed already, not active) is still this run's
        # on disk, and still converted (#2085).
        trajectory_started = False
        # Whether the run got past the tick loop, the MetricConditions and
        # the coverage's end: only then is ``result`` the run's verdict, which
        # the trajectory log ends with and the code after the cleanup writes.
        # Until then an error is on its way (a dead CommonRoad worker, a
        # Ctrl-C during the metrics), and ``result`` may still be the verdict
        # of the tick loop alone (#2067).
        verdict_final = False
        # The scenario's seed is the run's (autoware_carla_scenario.seed): what
        # setup() builds with no seed of its own draws from it.  The one before
        # comes back when the run ends.
        previous_seed = set_run_seed(seed)
        logger.info("[%s] Seed: %d", scenario_name, seed)

        try:
            # Let the traffic backend get ready before anything is spawned: this
            # is where the TrafficManager is put in step with the world and
            # seeded (a seed only decides anything if it is set before the first
            # autopilot call), and where a backend that cannot run at all -- a
            # simulator that is not installed -- refuses.  Inside the try, so a
            # refusal still gets the cleanup every other failure gets.
            # How far drivers see, the grip the road leaves the tires and the
            # conditions the weather renders are what this run sets, not what
            # the last run's left in the same episode (a soft world reset
            # keeps it).
            forget_visibility()
            forget_tire_friction(world)
            forget_weather_conditions()
            # The weather rules too: the scenario's own, or the default ones.
            # A batch builds every case before any runs, and building one
            # follows its rules, so without this every case would run under
            # the rules of the last one built (#1936).
            _follow_weather_rules(scenario)
            # CARLA's pedestrian navigation (the AI walker controllers' choice
            # of where to go) from the run's seed, before any walker is spawned:
            # after the map's navigation mesh is probed, so that the probe's
            # draws (the first run on a world only) come before the run's
            # sequence and every run draws the same after its seed (#2448).
            seed_navigation(world, seed)
            backend.prepare(
                TrafficContext(
                    client=self._client,
                    world=world,
                    map_name=_map_name_of(world),
                    xodr_path=self._xodr_path,
                    # The step the world actually got, not a constant that
                    # happens to match it: a backend stepping a second simulator
                    # against the wrong number drifts silently.
                    fixed_delta_seconds=self._fixed_delta_seconds,
                    random_seed=seed,
                    output_dir=self.output_dir,
                    # A batch shares output_dir: what the backend writes per
                    # run goes under the run's stem (run_outputs).
                    file_stem=file_stem,
                )
            )
            # What the run's road users draw their parameters from, for the
            # ODD's probes of them (odd.traffic_probes).
            record_run_parameters(
                backend.vehicle_parameters,
                backend.pedestrian_parameters,
                backend.bicycle_parameters,
            )
            logger.info("[%s] Traffic: %s", scenario_name, backend.describe())

            logger.info("[%s] === Setup start ===", scenario_name)
            # A retry, or a re-run, of the same scenario object calls setup()
            # on it again: what the earlier attempt registered -- conditions
            # that may have latched, actions, callbacks, entities, coverage,
            # measures -- goes, and what __init__ registered stays.  Before
            # set_traffic_backend(), so the backend is handed only to actions
            # this run has.
            scenario._reset_registrations()
            scenario.set_client(self._client, tm_port=self._backend_tm_port)
            # Before setup(), because setup() is where a scenario spawns and
            # registers its NPCs, and register_entity() passes the backend on.
            scenario.set_traffic_backend(backend)
            # A logical scenario's route is process-wide, like the signal
            # controllers: one left by the previous scenario of a batch must
            # not be read as this one's.  A scenario with a route sets its own
            # in setup().
            from .route import clear_scenario_route  # noqa: PLC0415

            clear_scenario_route()
            # Who controls which entity is process-wide too: an action of the
            # previous scenario that never finished holds nothing in this one.
            reset_control_slots()
            # So is how a road user is reported to the policy: a fault the
            # previous scenario injected misreports nothing in this one.
            reset_perception_faults()
            scenario.setup()
            # Before the warm-up: see check_required_blueprints.
            check_required_blueprints(scenario.registered_actions(), world)
            # What setup() registered may need a backend the queue could not
            # see before (a Python scenario's actions): started now, before
            # the run ticks, or the run is refused.
            if self.preparer is not None:
                preparer: BackendPreparer = self.preparer
                preparer.prepare_actions(
                    scenario.registered_actions(), log_dir=self.output_dir
                )
            # Setup is where a scenario may still name a destination the config
            # did not, so an ego that cannot start without one is checked once
            # setup returns -- and here rather than inside `_setup_ego_spawn`,
            # which a scenario that snaps its own spawn never calls.
            scenario.require_goal()
            self._warn_if_route_leaves_odd(scenario_name, scenario)
            # What the ODD's measures read is built now, not on the first tick
            # that reads them: the vehicle-ahead measures' routing graph takes
            # tens of seconds on a large map.  Not for a measure the scenario
            # replaced, which reads what its own reader reads.
            prepare_measures(self.odd, scenario)
            logger.info("[%s] Spawning ego vehicle ...", scenario_name)
            if isinstance(ego, EgoVehicle):
                ego.set_output_stem(self.output_dir / file_stem)
            ego_actor = ego.spawn(world, scenario.ego_config)
            logger.info(
                "[%s] Ego spawned: id=%d blueprint=%s",
                scenario_name,
                ego_actor.id,
                ego_actor.type_id,
            )
            # A typed local of the type adopt() takes.
            adopted: DrivenEntity = ego
            backend.adopt(adopted)

            # Register ego existence fail condition so the scenario fails
            # immediately if the ego is destroyed (e.g. falls through map).
            scenario.register_fail_condition(
                EntityExistenceCondition(EGO_ROLE_NAME, label="ego_existence")
            )
            # A run whose spawn left its road user or prop out of the scene
            # (CARLA refused it, or it had no place) did not set up the
            # scenario: invalid, not a pass of a hazard that never appeared.
            spawns = [
                action
                for action in scenario._pre_tick_actions + scenario._post_tick_actions
                if isinstance(action, SpawnAction)
            ]
            if spawns:
                scenario.register_invalid_condition(
                    SpawnRefusedCondition(spawns, label="spawn_refused")
                )

            # Start the native CARLA recorder now that the ego exists, so a
            # replay of it (CARLA's own replayer) shows the warm-up below too;
            # the trajectory log's warmup record says how many frames that is.
            output_path = self.output_dir / f"{file_stem}.log"
            output_path.parent.mkdir(parents=True, exist_ok=True)
            try:
                # Absolute: the CARLA server resolves a relative path against
                # its own directory, not this process's (#2382).  Not
                # resolved: a symlinked output_dir keeps the spelling it was
                # given, which a server in another mount namespace may share
                # where it does not share the link's target.
                recorder_reply = self._client.start_recorder(
                    str(output_path.absolute())
                )
            except RuntimeError as error:
                # CARLA 0.10 (UE5) can refuse start_recorder; a missing replay
                # log must not fail an otherwise healthy scenario run.
                logger.warning(
                    "[%s] CARLA recorder unavailable (%s); continuing without a replay log",
                    scenario_name,
                    error,
                )
            else:
                # CARLA does not raise when it cannot open the file: it answers
                # "" and stays off (ACarlaRecorder::Start), where it answers the
                # file's name otherwise (#4439).  An empty answer counts as a
                # failure only when no file was written either, so a server
                # that records without naming the file still records.
                if not recorder_reply and not output_path.exists():
                    logger.warning(
                        "[%s] CARLA recorder unavailable (the server could not "
                        "open %s: a remote or containerised server needs a path "
                        "it can write); continuing without a replay log",
                        scenario_name,
                        output_path.absolute(),
                    )
                else:
                    recording_started = True
            if recording_started:
                recording_start_frame = int(world.get_snapshot().frame)
                logger.info("[%s] Recording to %s", scenario_name, output_path)

            # Warm-up ticks: let physics and TrafficManager stabilise
            # before the main loop begins.
            for _ in range(scenario.STABILIZE_TICKS):
                self._hold_vehicles_still(world)
                self._pace_tick()
                world.tick()

            # The scenario's initialization phase: the actor exists and
            # physics have settled, but the clock has not started and no
            # condition has been evaluated.  Everything registered with
            # register_init() runs here -- putting the world in the state the
            # run starts from, and handing an ego that plans its own route the
            # mission it needs before the wait below asks whether it is ready.
            logger.info("[%s] === Init actions ===", scenario_name)
            self._run_init(world, scenario)

            # Let the ego entity bring up whatever it needs now that the actor
            # exists and physics have settled (e.g. sensors and an external
            # driver session).  It is told first what every vehicle starts at,
            # for an entity that plays the run-up to the first frame.
            ego.set_initial_speeds(scenario.initial_speeds_mps(ego_actor))
            ego.on_scenario_start(world)

            self._wait_for_ego(world, ego, scenario_name)

            if not ego.termination_requested:
                # The init phase is over: the ego is ready and the clock is about to
                # start, so the brakes that held everything still come off before
                # anything is handed to TrafficManager or given a speed.  The
                # conditions are prepared first, and the road users' collision
                # sensors attached: from here on the vehicles move, and a
                # contact on the ticks before the first check is heard
                # (#3122).
                _prepare_conditions(scenario, world, scenario_name)
                # The road users' own collisions and falls, logged (not judged).
                event_monitor = _collision_event_monitor(backend)
                event_monitor.prepare(world)
                self._release_vehicles(world)
                # ... and are let come off: a vehicle's inputs follow its control
                # at Chaos's rates (a full brake falls at 10/s, the handbrake at
                # 12/s), so a brake let go of on the tick a speed is given still
                # bled 0.9 km/h off a 10 km/h start, which the run then spent
                # seconds making up.  Before the backend drives anything.
                # After each of those ticks, a vehicle whose handbrake is
                # still on is released again: an ego driven by Ackermann
                # control from outside can come out of the release with it
                # latched, and nothing else would ever take it off.
                for attempt in range(1, _brake_release_ticks(world) + 1):
                    self._pace_tick()
                    world.tick()
                    self._release_latched_vehicles(world, attempt, scenario_name)
                    if isinstance(ego, EgoVehicle):
                        ego.on_brake_release_tick(world)
                        if ego.termination_requested:
                            break

            if ego.termination_requested:
                # A driver can stop while waiting for readiness or on a release tick.
                # Neither reached the scenario clock or its first condition check.
                logger.info(
                    "[%s] Ego entity requested termination before the run began",
                    scenario_name,
                )
                result = _termination_result(ego.termination_reason, 0.0, [])
            else:
                # Traffic last, and only now: the world has been ticking through
                # the wait above, and a car the backend was already driving would
                # have spent that time going -- away from the scenario it was placed
                # for, before its own pre-tick actions had said how it should drive.
                # When the ego opts out (an ExternallyDrivenEgo), its actor is named
                # here so external control can drive it instead: one authority per
                # vehicle, passed as data rather than assumed by the backend.
                skip_ids: set[int] = set()
                if not ego.use_autopilot and ego_actor is not None:
                    skip_ids.add(ego_actor.id)

                backend.start(world, skip_actor_ids=skip_ids)

                # Initial speeds last of all, so they are the speeds the scenario
                # starts at rather than ones a long wait has bled off.
                scenario.set_initial_speed(ego_actor)

                _set_warmup_done(True)

                if recording_started:
                    warmup_ticks = (
                        int(world.get_snapshot().frame) - recording_start_frame
                    )
                    logger.info(
                        "[%s] Warm-up took %d tick(s) of the recording",
                        scenario_name,
                        warmup_ticks,
                    )

                # The default timeout, unless the scenario registered its own.
                _register_default_timeout(scenario, timeout_seconds, scenario_name)

                logger.info("[%s] === Tick loop start ===", scenario_name)
                # The clock starts here, after the ego is ready: an entity that
                # needs a stack to come up would otherwise spend most of the
                # scenario's timeout booting.
                clock = _ScenarioClock(world)
                # The motion of everything on the road, recorded from the ticks
                # this loop steps -- in-process, so no second client has to follow
                # the world from outside.
                trajectory.start(world)
                trajectory_started = trajectory.active
                # What it was asked to run: rollouts of one scenario share the
                # hash and differ in seed (scenario-wosac).
                trajectory.record_run(seed, scenario.scenario_hash)
                clock_start_frame = int(world.get_snapshot().frame)
                # The file starts where the clock does; the recording, warmup_ticks
                # frames earlier.
                trajectory.record_warmup(
                    warmup_ticks,
                    recording_start_frame if recording_started else -1,
                    clock_start_frame,
                )
                if self.rerun is not None:
                    # The ego's sensors, from the clock's first frame, beside the
                    # trajectory log (rerun.lidar / rerun.cameras; nothing otherwise).
                    lidar_converter: RerunConverter = self.rerun
                    lidar_converter.start_sensors(
                        trajectory.path, file_stem, clock_start_frame
                    )
                if self.t4 is not None:
                    # The run as a T4 dataset, from the clock's first frame, with
                    # sensors of its own on the ego (t4.enabled).
                    t4_recorder: T4Recorder = self.t4
                    t4_recording = t4_recorder.start(
                        self.output_dir,
                        file_stem,
                        world,
                        ego_actor,
                        clock_start_frame,
                        scenario_name,
                        short_map_name(_map_name_of(world)),
                        self.lanelet2_path,
                    )
                trajectory.record(world, clock.simulated)
                trajectory.record_markers(_ego_markers(ego))
                trajectory.record_control(_ego_control(ego))
                trajectory.record_route(_ego_route(ego))
                if self.t4scene is not None:
                    trajectory.record_driver_scene(ego)
                # What the run covers: the attributes of the run's ODD, sampled
                # on every tick and judged against its modules, then the
                # scenario's own items, declared in setup() with register_cover().
                reset_probes()
                # An ODD that maps its taxonomy onto scenario measures reads this
                # scenario's, its own replacements included.
                set_measured_scenario(scenario)
                reset_ego_progress()
                metric_recorder = _metric_recorder(scenario)
                # Walkers measured outside a run (or by a run that never reached
                # its cleanup) are not this run's.
                forget_walkers()
                # A drawn case's effects -- what the scenario stages, which the
                # case drew -- are measured too, for the drift view.
                effect_measures: Dict[str, str] = _effect_measures(scenario, case)
                coverage = CoverageCollector(
                    scenario._cover_items,
                    scenario._cross_items,
                    odd=self.odd,
                    effect_measures=effect_measures,
                )
                coverage.start(world, clock.simulated)

                # Tick loop
                while not scenario.is_done():
                    # Read once before the world advances and once after, because
                    # on the simulated clock those are a whole `fixed_delta_seconds`
                    # apart rather than the sliver of real time a tick takes.  Each
                    # half of the loop is told the time of the world it is looking
                    # at: a pre-tick action acts on the world as it stands, and
                    # everything below `world.tick()` observes the world it has
                    # become.  Handing the earlier reading to both would date every
                    # post-tick observation one step early.
                    pre_tick_elapsed = clock.simulated
                    tick_count += 1

                    # Pre-tick actions (receive the time they act at)
                    for action in scenario._pre_tick_actions:
                        action.tick(world, pre_tick_elapsed)

                    # Pre-tick callbacks
                    for cb in scenario._pre_tick_callbacks:
                        cb(world)

                    self._pace_tick()
                    world.tick()

                    # The world has advanced; everything from here reads the time
                    # it advanced to.
                    elapsed = clock.simulated
                    last_elapsed = elapsed
                    # Read with the time, so that a tick cut short before the
                    # NPC monitor's own still ends the contacts on one tick.
                    last_frame = int(world.get_snapshot().frame)
                    trajectory.record(world, elapsed)

                    # Give the ego entity a chance to drive itself before the
                    # scenario's own post-tick hooks observe the new state.
                    ego.on_tick(world, elapsed)
                    # After the ego's tick: a driver policy's ego has just handed
                    # the dataset what its sensors took on it.
                    if t4_recording is not None:
                        t4_recording.record(world)
                    trajectory.record_markers(_ego_markers(ego))
                    trajectory.record_control(_ego_control(ego))
                    trajectory.record_route(_ego_route(ego))
                    if self.t4scene is not None:
                        trajectory.record_driver_scene(ego)

                    # Then the traffic, which reacts to where the ego now is.
                    # See TrafficBackend.tick for what a backend does with this.
                    backend.tick(world, elapsed)

                    # Post-tick actions (receive elapsed)
                    for action in scenario._post_tick_actions:
                        action.tick(world, elapsed)

                    # Post-tick callbacks
                    for cb in scenario._post_tick_callbacks:
                        cb(world)

                    # Where every action is in its lifecycle after this tick: the
                    # pre-tick ones acted on the frame just recorded, the post-tick
                    # ones on what it showed.
                    for phase, actions in (
                        ("pre_tick", scenario._pre_tick_actions),
                        ("post_tick", scenario._post_tick_actions),
                    ):
                        for i, action in enumerate(actions):
                            trajectory.record_action(
                                phase,
                                i,
                                action.label,
                                type(action).__name__,
                                action.state.value,
                            )
                            # What it sampled this tick (NADE's adversities),
                            # with the run's weight beside the action's own
                            # (#2815).
                            for event in action.take_adversity_events():
                                trajectory.record_adversity(
                                    action.label,
                                    event,
                                    scenario.importance_sampling_weight,
                                )
                            for arrival in action.take_waypoint_arrivals():
                                trajectory.record_waypoint_arrival(
                                    action.label, arrival
                                )
                            for entity, actor_id in action.take_spawns():
                                trajectory.record_spawn(
                                    action.label,
                                    entity,
                                    actor_id,
                                    action.recorded_track(entity),
                                )
                            for entity, actor_id in action.take_despawns():
                                trajectory.record_despawn(
                                    action.label, entity, actor_id
                                )
                    if event_monitor is not None:
                        collisions, falls, fallen_gone = event_monitor.tick(
                            world, elapsed
                        )
                        for collision in collisions:
                            trajectory.record_collision(collision)
                        for fall in falls:
                            trajectory.record_walker_fallen(fall)
                        for entity, actor_id in fallen_gone:
                            trajectory.record_despawn(
                                "fallen walker", entity, actor_id, "fallen"
                            )

                    # How far the ego has got, which tells a run out of time
                    # apart (ego_progress).
                    track_ego_progress(world, elapsed)
                    # The frames the MetricConditions are judged on once the run
                    # is over, with the weight the actions above leave the run
                    # with: the weaving metrics and the weight are read off them.
                    if metric_recorder is not None:
                        metric_recorder.record(
                            world, elapsed, scenario.importance_sampling_weight
                        )

                    # Coverage samples the world the hooks above have acted on.
                    coverage.tick(world, elapsed)

                    # Periodic ego OpenDRIVE position log
                    if tick_count % _CONDITION_LOG_INTERVAL == 0:
                        _log_ego_opendrive_position(
                            world, scenario_name, elapsed, tick_count
                        )

                    # The conditions only read the world: while they are checked, a
                    # role name no actor has is looked for with one walk of the actors
                    # (held_actor_lookups), not one a condition.
                    with held_actor_lookups():
                        # Check invalid conditions: first, so that on a tick one
                        # holds the run is invalid whatever else holds -- the
                        # scenario was not set up, so a pass or a failure on it is
                        # not about the scenario.  The fail conditions that held
                        # are named in the result (docs/usage.md).
                        for i, condition in enumerate(_invalid_conditions(scenario)):
                            check = condition.check(world, elapsed)
                            trajectory.record_condition(
                                "invalid", i, condition.label, check is not None
                            )
                            if check is not None:
                                logger.info(
                                    "[%s] Invalid condition [%d](%s) HELD: %s",
                                    scenario_name,
                                    i,
                                    condition.label,
                                    check.message,
                                )
                                result = _invalid_result(
                                    _status_label("invalid", i, condition),
                                    elapsed,
                                    check.message,
                                    _condition_statuses(
                                        scenario, world, elapsed, scenario_name
                                    ),
                                )
                                ended_by_condition = True
                                break

                        if result is not None:
                            break

                        # Check pass conditions
                        for i, condition in enumerate(scenario._pass_conditions):
                            check = condition.check(world, elapsed)
                            trajectory.record_condition(
                                "pass", i, condition.label, check is not None
                            )
                            if check is not None:
                                logger.info(
                                    "[%s] Pass condition [%d](%s) SATISFIED: %s",
                                    scenario_name,
                                    i,
                                    condition.label,
                                    check.message,
                                )
                                # The tick the run ends on, not a time the
                                # condition's result may carry from earlier
                                # (#2685); its message says what happened when.
                                result = ScenarioResult(
                                    passed=True,
                                    message=check.message,
                                    elapsed_seconds=elapsed,
                                    condition_statuses=_condition_statuses(
                                        scenario, world, elapsed, scenario_name
                                    ),
                                )
                                ended_by_condition = True
                                break
                            if tick_count % _CONDITION_LOG_INTERVAL == 0:
                                logger.info(
                                    "[%s] Pass condition [%d](%s) pending at t=%.2fs (tick %d)",
                                    scenario_name,
                                    i,
                                    condition.label,
                                    elapsed,
                                    tick_count,
                                )

                        if result is not None:
                            break

                        # Check fail conditions
                        for i, condition in enumerate(scenario._fail_conditions):
                            if is_post_run(condition):
                                # A MetricCondition: judged once the run is over.
                                continue
                            check = condition.check(world, elapsed)
                            trajectory.record_condition(
                                "fail", i, condition.label, check is not None
                            )
                            if check is not None:
                                logger.info(
                                    "[%s] Fail condition [%d](%s) TRIGGERED: %s",
                                    scenario_name,
                                    i,
                                    condition.label,
                                    check.message,
                                )
                                statuses = _condition_statuses(
                                    scenario, world, elapsed, scenario_name
                                )
                                result = ScenarioResult(
                                    passed=False,
                                    message=check.message,
                                    # The tick the run ends on, as for a
                                    # pass (#2685): Failure.at, coverage's
                                    # failed_at and the MetricConditions'
                                    # judgement all read it.
                                    elapsed_seconds=elapsed,
                                    condition_statuses=statuses,
                                    failure=_failure(
                                        _status_label("fail", i, condition),
                                        scenario.fail_category(i),
                                        elapsed,
                                        check.message,
                                        statuses,
                                    ),
                                )
                                ended_by_condition = True
                                break

                        if result is not None:
                            break

                    # An ego entity can ask to stop early (e.g. the driver policy
                    # signalled termination).  Conditions are checked first so a
                    # pass, fail or invalid condition firing on the same tick
                    # still decides the outcome;
                    # on its own, an early stop is not a pass.
                    if ego.termination_requested:
                        logger.info(
                            "[%s] Ego entity requested termination at t=%.2fs (tick %d)",
                            scenario_name,
                            elapsed,
                            tick_count,
                        )
                        result = _termination_result(
                            ego.termination_reason,
                            elapsed,
                            _condition_statuses(
                                scenario, world, elapsed, scenario_name
                            ),
                        )
                        break

                # If the loop exited via is_done() with no result, treat as
                # passed, with each registered condition's status, as on the
                # other paths (#2243).
                if result is None:
                    elapsed = clock.simulated
                    result = ScenarioResult(
                        passed=True,
                        message="Scenario completed successfully",
                        elapsed_seconds=elapsed,
                        condition_statuses=_condition_statuses(
                            scenario, world, elapsed, scenario_name
                        ),
                    )

                # The MetricConditions, on the metrics of the recorded frames,
                # while the run's map is still loaded.
                loop_result: ScenarioResult = result
                try:
                    # Not for a run that did not test its scenario: what its
                    # metrics read is not about the scenario either.
                    if result.invalid is None:
                        result = _judge_metrics(
                            scenario,
                            metric_recorder,
                            world,
                            loop_result,
                            scenario_name,
                            trajectory,
                            ended_by_condition=ended_by_condition,
                        )
                    else:
                        # Their statuses say so, as for the other runs not
                        # judged on them (#4234).
                        result = _metrics_not_judged(
                            scenario, world, loop_result, _INVALID_RUN_NOT_JUDGED
                        )
                except Exception as error:
                    # A pass the metrics could not judge cannot be trusted:
                    # the run errors (a dead CommonRoad worker, a metric that
                    # read nothing, a route that cannot be placed).  A
                    # failure stands -- a metric can only fail a run -- and
                    # is written: raised, it would be lost, the case retried
                    # and a retry that passes reported (#3585).
                    if loop_result.passed:
                        raise
                    logger.error(
                        "[%s] Judging the metric conditions failed; the run's "
                        "failure stands (%s), its metric conditions not judged",
                        scenario_name,
                        loop_result.message,
                        exc_info=True,
                    )
                    result = _metrics_not_judged(
                        scenario,
                        world,
                        loop_result,
                        f"{type(error).__name__}: {error}",
                    )

                # Sampled before teardown, while the ego still exists.  Best
                # effort, as the coverage file (#2747): it does not judge the
                # run, whose verdict is decided by now.  A collector whose end
                # failed writes no file rather than one without its end.
                try:
                    coverage.end(world, clock.simulated)
                except Exception:  # noqa: BLE001 - the verdict matters more
                    logger.warning(
                        "[%s] Sampling the coverage at the run's end failed; "
                        "no coverage file is written",
                        scenario_name,
                        exc_info=True,
                    )
                    coverage = None
                verdict_final = True

        except Exception:
            # A call to the server that failed -- a tick that timed out, above
            # all -- may be a server that is gone: asked now, in a few
            # seconds, before the teardown below makes a call to it per
            # sensor and actor, each waiting out the client's timeout (#3459).
            self._server_gone(scenario_name)
            raise
        finally:
            set_run_seed(previous_seed)
            set_measured_scenario(None)
            reset_ego_progress()
            # The walkers the trajectory runs and the vehicles led out of their
            # junctions measured were this run's.
            forget_walkers()
            # As were the walkers a controller drove.  Forgotten only, with no
            # call to the server (one that died mid-run would hold each call
            # for the client's timeout): the controllers are actors, which the
            # world reset and the next run's leftovers' sweep destroy.
            forget_all()
            logger.info("[%s] === Cleanup start ===", scenario_name)
            _set_warmup_done(False)
            _clear_entry_speeds()

            # Let the ego entity tear down its own resources (driver session,
            # sensors) while the world is still alive.
            try:
                ego.on_scenario_end(world)
            except Exception:
                logger.warning(
                    "[%s] Ego entity teardown failed",
                    scenario_name,
                    exc_info=True,
                )
                self._server_gone(scenario_name)
            # The ego's base_link was this run's: the ego forgets it in its
            # on_scenario_end, which may have failed before it did.  Right
            # here, before any later step of the cleanup can raise past it.
            # So is its stack's localization estimate, which the frames the
            # metrics are judged on hold already.
            clear_ego_base_link()
            clear_ego_localization()

            # Stop and destroy the sensors the conditions started listening,
            # through their own handles, while the world is still the run's:
            # a sensor destroyed through any other handle (the leftovers'
            # sweep, a reload) leaves its stream subscribed on the client,
            # which can abort the process later (BaseCondition.close).
            try:
                scenario.close_conditions()
            except Exception:
                logger.warning(
                    "[%s] Closing the conditions failed",
                    scenario_name,
                    exc_info=True,
                )
            if event_monitor is not None:
                # The contacts still under way end with the run, however it
                # ended, while the trajectory log is still open to take them.
                try:
                    for collision in event_monitor.finish(last_elapsed, last_frame):
                        trajectory.record_collision(collision)
                except Exception:
                    logger.warning(
                        "[%s] Ending the NPC contacts still under way failed",
                        scenario_name,
                        exc_info=True,
                    )
                # Its sensors, through their own handles, as the conditions'.
                event_monitor.close()
            # And the props a SpawnAction placed: the leftovers' sweep takes
            # vehicles, walkers and sensors, not static props.
            clear_props()
            # And the run's signal controllers (#1599).
            clear_signal_controllers()
            clear_green_arrows()

            # The T4 dataset's sensors go before the ego they are on.
            if t4_recording is not None:
                t4_recording.close()

            # Explicitly destroy the ego vehicle so it does not persist
            # if the map reload fails later.
            try:
                ego.destroy()
                logger.info("[%s] Ego vehicle destroyed", scenario_name)
            except Exception:
                logger.warning(
                    "[%s] Failed to destroy ego vehicle",
                    scenario_name,
                    exc_info=True,
                )
                self._server_gone(scenario_name)

            # Not on a server that is gone: the recorder is the server's alone
            # (#3459).
            if recording_started and self._server_lost:
                logger.warning(
                    "[%s] The CARLA recorder is not stopped: the server is gone",
                    scenario_name,
                )
            elif recording_started:
                try:
                    self._client.stop_recorder()
                    logger.info("[%s] Recorder stopped", scenario_name)
                except Exception:
                    # The trajectory log's verdict and close below still go.
                    logger.warning(
                        "[%s] Stopping the CARLA recorder failed",
                        scenario_name,
                        exc_info=True,
                    )
            if self.rerun is not None:
                lidar_recording: RerunConverter = self.rerun
                lidar_recording.stop_sensors()
            # Whether this run's log is on disk for the converter: closed
            # here, or closed already by a recorder that failed writing it
            # (it logged why), which leaves the records up to the failure and
            # no result record -- converted all the same, as a run that
            # raised is (#2085).
            log_on_disk = trajectory.active
            if log_on_disk:
                if result is not None and verdict_final:
                    trajectory.record_result(result)
                trajectory.close()
                logger.info(
                    "[%s] Trajectory written to %s", scenario_name, trajectory.path
                )
            elif trajectory_started and trajectory.path.exists():
                logger.warning(
                    "[%s] Trajectory recording stopped early; the partial log "
                    "is kept at %s",
                    scenario_name,
                    trajectory.path,
                )
                log_on_disk = True
            if log_on_disk:
                if self.rerun is not None:
                    # Converted in the background while the next case runs;
                    # the run waits for it at its end (rerun.py).  A log
                    # without its result record (the recorder failed writing
                    # it) is converted with the result JSON beside it, so a
                    # run with a result hands its log over once that is
                    # written, below: handed over now, the converter could
                    # read it while it is written.
                    if result is not None and verdict_final:
                        result.rerun_recording = str(recording_path(trajectory.path))
                        rerun_log = trajectory.path
                    else:
                        # An exception is on its way: no result is written,
                        # and the log, without its result record, is
                        # converted now.
                        converter: RerunConverter = self.rerun
                        self.last_rerun_recording = str(
                            converter.submit(trajectory.path, file_stem)
                        )
                if self.t4scene is not None:
                    # Best effort, as the log itself: a failure is logged.
                    exporter: T4SceneExporter = self.t4scene
                    exporter.export(trajectory.path)

            # Before close(), which forgets what it counts.
            traffic_record = _traffic_record(backend, scenario_name)
            # Close the backend so the next run starts with a fresh one --
            # for the TrafficManager that resets its InMemoryMap cache and
            # internal state, for a backend with a process of its own it is
            # that process going away.
            try:
                backend.close()
            except Exception:
                logger.warning(
                    "[%s] Traffic backend teardown failed",
                    scenario_name,
                    exc_info=True,
                )
            logger.info("[%s] === Cleanup done ===", scenario_name)

        if result is not None:
            status = result.verdict.upper()
            logger.info(
                "[%s] Result: %s — %s (%.2fs)",
                scenario_name,
                status,
                result.message,
                result.elapsed_seconds,
            )
            json_path = self.output_dir / f"{file_stem}{RESULT_SUFFIX}"
            json_path.parent.mkdir(parents=True, exist_ok=True)
            try:
                # The coverage file and the gate record go before the result:
                # a job killed after writing its result then holds its gate
                # record too, if its scenario has a gate, and a sweep's job
                # left with a result and no record ran one without a gate
                # (gate.evaluate's _errored_jobs, #1840).
                # Best effort, as the gate record: a coverage file that cannot
                # be written (a full disk) is logged, and the run's result is
                # still written -- without it the queue would run the finished
                # case again (#2747).
                if coverage is not None:
                    coverage_path = self.output_dir / f"{file_stem}{COVERAGE_SUFFIX}"
                    try:
                        _record_run(coverage, case, result, scenario.outcome_weight)
                        coverage.write(coverage_path, scenario_name)
                    except Exception:  # noqa: BLE001 - the result matters more
                        logger.warning(
                            "[%s] could not write the coverage file %s",
                            scenario_name,
                            coverage_path,
                            exc_info=True,
                        )
                    else:
                        logger.info(
                            "[%s] Coverage written to: %s",
                            scenario_name,
                            coverage_path,
                        )
                _write_gate_record(
                    self.output_dir,
                    file_stem,
                    scenario,
                    result,
                    result_follows=True,
                )
                _write_result(
                    json_path,
                    self.output_dir,
                    file_stem,
                    scenario,
                    result,
                    traffic_record,
                )
            finally:
                if rerun_log is not None and self.rerun is not None:
                    written: RerunConverter = self.rerun
                    self.last_rerun_recording = str(
                        written.submit(rerun_log, file_stem)
                    )
            logger.info("[%s] Result JSON written to: %s", scenario_name, json_path)

        return result


#: How long (s) a held vehicle's brakes take to come off once let go of:
#: Chaos's brake input falls at 10/s, its handbrake at 12/s.
BRAKE_RELEASE_S: float = 0.1


def _brake_release_ticks(world: "carla.World") -> int:
    """The ticks of *world* the held brakes take to come off
    (:data:`BRAKE_RELEASE_S`, whole ticks, at least one)."""
    from .constants import tick_seconds  # noqa: PLC0415

    # A world whose tick cannot be read (a stand-in) ticks the default.
    try:
        dt = tick_seconds(world)
    except AttributeError:
        dt = FIXED_DELTA_SECONDS
    except RuntimeError:
        dt = FIXED_DELTA_SECONDS
    if not dt > 0.0:
        return 1
    return max(1, int(math.ceil(BRAKE_RELEASE_S / dt - 1e-9)))
