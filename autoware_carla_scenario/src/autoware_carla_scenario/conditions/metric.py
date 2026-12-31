"""A condition on a metric: how the ego drove, judged once the run is over."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, ClassVar, Optional

from ..failure import FailureCategory
from ..metrics import (
    _FAILURE_CATEGORIES,
    BUILT_IN_METRICS,
    ROUTE_METRICS,
    TIMED_ROUTE_METRICS,
)
from ..reference_route import RouteInput
from .base import BaseCondition, ScenarioResult
from .comparison import ComparisonRule, ScalarComparisonRule
from ..number_settings import is_finite

if TYPE_CHECKING:
    import typesafe_carla.carla as carla

__all__ = ["MetricCondition"]


class MetricCondition(BaseCondition):
    """Fails a run whose metric was NG for longer than *max_ng_seconds*.

    A metric (:mod:`autoware_carla_scenario.metrics`) reads how the ego drives
    -- whether it collides, leaves the road, how close it comes to other road
    users, how critical CriMe and CommonRoad-Reach find the moment.  An ODD
    does not map onto one (it is an outcome, not a condition of the domain); a
    run is judged on it with this condition instead, a fail condition only::

        scenario.register_fail_condition(
            MetricCondition(COLLISION_AT_FAULT, label="collision at fault")
        )
        scenario.register_fail_condition(
            MetricCondition(CRIME_TTC_S, ComparisonRule.LESS_THAN, 1.5,
                            max_ng_seconds=0.5, label="TTC under 1.5 s")
        )

    Metrics are computed once the run is over, in a batch: the runner records
    the road users every tick, and when the run ends replays them on the
    world's map (``docs/metrics.md``, "How metrics are computed").  A frame
    is **NG** when the metric satisfies the comparison.  Each NG frame counts
    for the time until the next frame evaluated (the last, until the run's
    end: a metric sampled less often than every tick reads its last sample
    before then); the run fails when those add
    up to more than *max_ng_seconds* (by over ``1e-9`` s, so a clock summed
    tick by tick does not fail a run NG for exactly that long) -- with ``0``,
    at its first NG frame -- at the time they do, unless something else failed
    it earlier.  A frame the
    metric reads nothing in (no ego, no road user to measure from) is not NG.

    A condition that is not judged at all -- its metric is a heavy one and
    the heavy metrics are off, or the run recorded no frame -- neither fails
    nor passes the run, and says so: its details hold ``"judged": false`` and
    the ``reason`` (:meth:`mark_not_judged`).

    Being judged after the run, it neither ends a run early nor composes:
    :class:`~autoware_carla_scenario.conditions.PersistentCondition`, a NOT,
    an AND or an OR refuses one (*max_ng_seconds* is how long it must hold),
    and so does ``register_pass_condition``.

    A route metric (:data:`~autoware_carla_scenario.metrics.ROUTE_METRICS`:
    ``progress``, ``dist_to_gt_trajectory``, ...) reads the ego against the
    route it was expected to drive, which the condition is given as
    *reference*: AlpaSim's logged ground truth.  The conditions of one
    scenario judge the ego against one route (``register_fail_condition``
    refuses another)::

        route = ReferenceRoute([(0.0, 0.0), (50.0, 0.0), (80.0, 30.0)],
                               times_s=[0.0, 5.0, 9.0])
        scenario.register_fail_condition(
            MetricCondition(DIST_TO_GT_TRAJECTORY, ComparisonRule.GREATER_THAN,
                            1.5, reference=route, label="left the route")
        )

    Args:
        metric: The metric's key, e.g.
            :data:`~autoware_carla_scenario.metrics.OFFROAD`.
        rule: The comparison that makes a frame NG.  Defaults to
            :attr:`ComparisonRule.GREATER_THAN_OR_EQUAL`, so an event metric
            with *value* ``1`` reads "it happens".
        value: The threshold, in the metric's unit (``1`` or ``0`` for an
            event).
        tolerance: Tolerance for :attr:`ComparisonRule.EQUAL_TO`.
        max_ng_seconds: How long, in total, the metric may be NG before the run
            fails (simulated seconds, ``>= 0``).
        reference: The route a route metric reads the ego against, in
            CARLA's world frame (a
            :class:`~autoware_carla_scenario.reference_route.ReferenceRoute`)
            or in Autoware's ``map`` frame (a
            :class:`~autoware_carla_scenario.reference_route.MapRoute`, placed
            on the run's map once it is over); a timed one for
            ``progress_rel`` and ``dist_to_gt_location``.  ``None`` for every
            other metric.

    Raises:
        ValueError: If *metric* is not a built-in metric's key, or
            *tolerance* or *max_ng_seconds* is negative, or a route metric is
            given no *reference* (or ``progress_rel`` or
            ``dist_to_gt_location`` one that is not timed), or another metric
            is given one.
    """

    #: What tells the runner, and the conditions that wrap others, that this
    #: one is judged after the run (:func:`~.base.is_post_run`).
    IS_POST_RUN: ClassVar[bool] = True

    # Declared for the static check (docs/typecheck.md).
    _metric: str
    _unit: str
    _comparison: ScalarComparisonRule
    _max_ng_seconds: float
    _reference: Optional[RouteInput]
    _judgement: dict[str, float]
    _not_judged: str

    def __init__(
        self,
        metric: str,
        rule: ComparisonRule = ComparisonRule.GREATER_THAN_OR_EQUAL,
        value: float = 1.0,
        tolerance: float = 1e-6,
        *,
        max_ng_seconds: float = 0.0,
        label: str,
        reference: Optional[RouteInput] = None,
    ) -> None:
        super().__init__(label=label)
        if metric not in BUILT_IN_METRICS:
            known = ", ".join(sorted(BUILT_IN_METRICS))
            raise ValueError(
                f"MetricCondition: {metric!r} is not a metric; known: {known}"
            )
        if (
            isinstance(max_ng_seconds, bool)
            or not is_finite(max_ng_seconds)
            or max_ng_seconds < 0
        ):
            raise ValueError("max_ng_seconds must be non-negative and finite")
        if metric in ROUTE_METRICS:
            if reference is None:
                raise ValueError(
                    f"MetricCondition: {metric!r} is a route metric: give the "
                    "route it reads the ego against as reference"
                )
            if metric in TIMED_ROUTE_METRICS and not reference.timed:
                raise ValueError(
                    f"MetricCondition: {metric!r} needs a timed route: give "
                    "the reference times_s"
                )
        elif reference is not None:
            raise ValueError(
                f"MetricCondition: {metric!r} is not a route metric and reads "
                "no reference"
            )
        self._metric = metric
        self._unit = BUILT_IN_METRICS[metric].unit
        self._comparison = ScalarComparisonRule(
            field=metric, rule=rule, value=value, tolerance=tolerance
        )
        self._max_ng_seconds = float(max_ng_seconds)
        self._reference = reference
        self._judgement = {}
        self._not_judged = ""

    @property
    def metric(self) -> str:
        """The metric's key."""
        return self._metric

    @property
    def max_ng_seconds(self) -> float:
        """How long the metric may be NG before the run fails."""
        return self._max_ng_seconds

    @property
    def reference(self) -> Optional[RouteInput]:
        """The route a route metric reads the ego against; ``None`` for
        another metric."""
        return self._reference

    def failure_category(self) -> Optional[FailureCategory]:
        """What the metric reads: a collision metric
        :attr:`~FailureCategory.COLLISION`, the weaving ones
        :attr:`~FailureCategory.STABILITY`; ``None`` for one that reads more
        than one thing (off the road *or* a collision) or no failure."""
        return _FAILURE_CATEGORIES.get(self._metric)

    def get_details(self) -> dict[str, Any]:
        details: dict[str, Any] = {
            "metric": self._metric,
            "rule": self._comparison.rule.name,
            "value": self._comparison.value,
            "unit": self._unit,
            "tolerance": self._comparison.tolerance,
            "max_ng_seconds": self._max_ng_seconds,
        }
        # What the run found, a non-finite value (a CriMe BTN of inf, the
        # -inf of an unbounded required deceleration) as null: the result is
        # strict JSON, which has no Infinity (as the trajectory log writes
        # one).
        for key, found in self._judgement.items():
            details[key] = found if math.isfinite(found) else None
        if self._not_judged:
            details["judged"] = False
            details["reason"] = self._not_judged
        return details

    def mark_not_judged(self, reason: str) -> None:
        """Record that the run was not judged on this condition, for
        *reason* (e.g. ``"heavy metrics off"``): it neither fails nor passes
        the run, and :meth:`get_details` says so (``"judged": false`` and the
        ``reason``) in place of what a judgement found."""
        self._judgement = {}
        self._not_judged = reason
        self._last_satisfied = False
        self._last_message = f"not judged: {reason}"

    def is_ng(self, value: Optional[float]) -> bool:
        """Whether a frame reading *value* is NG."""
        return value is not None and self._comparison.satisfied(value)

    def judge(
        self,
        times: list[float],
        values: list[Optional[float]],
        end: Optional[float] = None,
    ) -> Optional[ScenarioResult]:
        """Judge the run on its metric's series: *values* read at *times*
        (simulated seconds, ascending), the run ending at *end* (the time of
        its last recorded frame, in the same time base as *times*).

        Each NG frame counts until the next frame; the last, until *end*
        (nothing before its own time).  A metric sampled less often than
        every tick reads its last sample up to a period before the run's
        end, which that sample's verdict holds for.  Without *end*, the last
        sample counts nothing.  Returns a result (``passed=True``: the fail
        condition holds) at the time the NG time first exceeds
        :attr:`max_ng_seconds`, ``None`` when it never does.  What it found --
        the NG time, when it first went NG, the most critical value -- is in
        :meth:`get_details` afterwards, a value that is not finite (a
        ``worst`` of ``inf``) as ``None``.

        An empty series (the run recorded no frame) judges nothing: the
        condition is marked not judged (:meth:`mark_not_judged`, "no frame
        recorded") rather than held, and ``None`` is returned.
        """
        self._not_judged = ""
        if len(times) == 0:
            self.mark_not_judged("no frame recorded")
            return None
        ng = 0.0
        first: Optional[float] = None
        worst: Optional[float] = None
        failed_at: Optional[float] = None
        for i in range(len(times)):
            value = values[i]
            if not self.is_ng(value):
                continue
            assert value is not None
            at = times[i]
            if first is None:
                first = at
            if worst is None or self._more_critical(value, worst):
                worst = value
            if i + 1 < len(times):
                span = max(times[i + 1] - at, 0.0)
            elif end is not None:
                span = max(end - at, 0.0)
            else:
                span = 0.0
            if failed_at is None:
                if self._max_ng_seconds == 0.0:
                    failed_at = at
                elif ng + span > self._max_ng_seconds + 1e-9:
                    # When, within this frame, the NG time crossed the limit.
                    # The times are running sums of the tick, so NG for
                    # exactly the limit can add up a hair over it: like the
                    # other time accumulators (ElapsedTimeCondition), compare
                    # with a 1e-9 s tolerance, or a run NG for exactly
                    # max_ng_seconds would fail though it was not NG for
                    # "more than" it.  Earlier frames may already have
                    # summed to within that tolerance over the limit, so
                    # clamp: the run fails no earlier than this frame went NG.
                    failed_at = at + max(self._max_ng_seconds - ng, 0.0)
            ng += span
        self._judgement = {"ng_seconds": ng}
        if first is not None:
            self._judgement["first_ng_at"] = first
        if worst is not None:
            self._judgement["worst"] = worst
        self._last_satisfied = failed_at is not None
        if failed_at is None:
            self._last_message = ""
            return None
        unit = f" {self._unit}" if self._unit else ""
        rule = f"{self._metric} {self._comparison.rule.text} "
        if self._max_ng_seconds == 0.0:
            # No NG time is allowed: the first NG frame fails the run, however
            # little time it counts (none, the last frame's), so say when it
            # was, not a total "more than 0.00s" it need not exceed (#2590).
            message = (
                f"{rule}{self._comparison.value:.3f}{unit} NG at {first:.2f}s "
                f"(worst {worst:.3f}{unit})"
            )
        else:
            message = (
                f"{rule}{self._comparison.value:.3f}{unit} for {ng:.2f}s in total "
                f"(more than {self._max_ng_seconds:.2f}s; first at {first:.2f}s, "
                f"worst {worst:.3f}{unit})"
            )
        self._last_message = message
        return ScenarioResult(passed=True, message=message, elapsed_seconds=failed_at)

    def _more_critical(self, value: float, than: float) -> bool:
        """Whether *value* is further into NG than *than*: below a threshold
        it is NG under, lower; above, higher; equal to it (within the
        tolerance), closer to it."""
        if self._comparison.rule == ComparisonRule.EQUAL_TO:
            target = self._comparison.value
            return abs(value - target) < abs(than - target)
        if self._comparison.rule in (
            ComparisonRule.LESS_THAN,
            ComparisonRule.LESS_THAN_OR_EQUAL,
        ):
            return value < than
        return value > than

    def check(self, world: "carla.World", elapsed: float) -> Optional[ScenarioResult]:
        """Nothing while the run goes: a metric is judged once it is over
        (:meth:`judge`)."""
        return None

    def reset(self) -> None:
        super().reset()
        self._judgement = {}
        self._not_judged = ""
