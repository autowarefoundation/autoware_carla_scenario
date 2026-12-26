"""Base classes and helpers for scenario pass/fail conditions."""

from __future__ import annotations

import functools
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Optional, Union

from ..entity_role import EntityRole
from ..failure import Failure, FailureCategory, InvalidRun

# Re-exported: it lives in entity_role, below this package, so a module that
# finds an actor by role need not import the conditions (and CARLA) for it.
from ..entity_role import find_actor_in_list as find_actor_in_list
from ..entity_role import find_actor_in_world
from ..traffic.base import warn_if_mesoscopic

if TYPE_CHECKING:
    import typesafe_carla.carla as carla


def is_post_run(condition: "BaseCondition") -> bool:
    """Whether *condition* is judged once the run is over rather than every
    tick (a :class:`~.metric.MetricCondition`).

    Recognised by the marker that class carries rather than by importing it.
    """
    return bool(getattr(type(condition), "IS_POST_RUN", False))


def reports_only_failure(condition: "BaseCondition") -> bool:
    """Whether *condition* only ever reports a failure: when it fires, its
    result is ``passed=False``, never ``passed=True``
    (:class:`~.collision.CollisionCondition`, :class:`~.timeout.TimeoutCondition`,
    ...).

    Such a class says so with ``REPORTS_ONLY_FAILURE: ClassVar[bool] = True``.
    A wrapper that counts only passing results (a
    :class:`~.persistent.PersistentCondition`) never fires around one.
    Recognised by the marker, as :func:`is_post_run` is, rather than by a list
    of classes.
    """
    return bool(getattr(type(condition), "REPORTS_ONLY_FAILURE", False))


def refuse_post_run(condition: "BaseCondition", owner: str) -> None:
    """Refuse to wrap *condition* in *owner* when it is judged after the run:
    a wrapper reads its condition every tick, where such a one reads nothing.

    Raises:
        ValueError: *condition* is judged after the run.
    """
    if is_post_run(condition):
        raise ValueError(
            f"{owner}: {condition.label!r} is a MetricCondition, judged once the "
            "run is over, not every tick: register it on its own with "
            "register_fail_condition (max_ng_seconds says how long it may hold)"
        )


def find_actor_by_role_name(
    world: "carla.World", role_name: Union[EntityRole, str]
) -> Optional["carla.Actor"]:
    """Find a single actor by its ``role_name`` attribute.

    Args:
        world: The CARLA world instance.
        role_name: The ``role_name`` attribute value to search for.
            Accepts both :class:`EntityRole` and plain ``str``.

    Returns:
        The matching actor, or ``None`` if no actor with that role name exists.
    """
    # By id once found: a scan of world.get_actors() walks every actor on the
    # map, and conditions look their entities up every tick.
    actor = find_actor_in_world(world, role_name)
    if actor is None:
        # Out of the world on purpose, not gone: says so once.
        warn_if_mesoscopic(str(role_name))
    return actor


@dataclass
class ConditionStatus:
    """Snapshot of a single condition's state when the scenario ended.

    Attributes:
        label: Human-readable identifier (e.g. ``"pass[0](elapsed_time_30s)"``).
        satisfied: Whether the condition fired (returned a result) at
            snapshot time -- a fail condition that fired is ``True``, though
            its result is a failure.
        message: Human-readable description of the state.
        condition_type: Class name of the condition (e.g. ``"TimeoutCondition"``).
        role: Whether this is a ``"pass"``, ``"fail"`` or ``"invalid"``
            condition.
        details: Structured key/value pairs specific to the condition type.
    """

    label: str
    satisfied: bool
    message: str
    condition_type: str = ""
    role: str = ""
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable nested dict."""
        return {
            "label": self.label,
            "satisfied": self.satisfied,
            "message": self.message,
            "condition_type": self.condition_type,
            "role": self.role,
            "details": self.details,
        }


#: The verdicts of a run (:attr:`ScenarioResult.verdict`), as its result
#: JSON writes them.  A batch's summary writes a fourth, ``"error"``, for a
#: case that raised rather than ran.
VERDICT_PASSED = "passed"
VERDICT_FAILED = "failed"
VERDICT_INVALID = "invalid"


@dataclass
class ScenarioResult:
    """Result of a scenario execution.

    Its :attr:`verdict` is ``passed``, ``failed`` or ``invalid``: a run an
    invalid condition ended (:attr:`invalid`) did not test its scenario, and
    is neither.  :attr:`passed` is ``False`` for it, so a reader that knows
    only :attr:`passed` never counts it as a pass.
    """

    passed: bool
    message: str
    elapsed_seconds: float
    condition_statuses: list[ConditionStatus] = field(default_factory=list)
    #: The Rerun recording made of the run's trajectory log
    #: (``rerun.enabled``, docs/usage.md), or ``None`` when none is made.
    rerun_recording: Optional[str] = None
    #: Why the run failed (:mod:`autoware_carla_scenario.failure`): ``None``
    #: when it passed, and in a condition's own result.
    failure: Optional[Failure] = None
    #: Why the run did not test its scenario (an invalid condition held):
    #: ``None`` unless its :attr:`verdict` is ``invalid``.
    invalid: Optional[InvalidRun] = None

    @property
    def verdict(self) -> str:
        """``"invalid"`` when an invalid condition ended the run, else
        ``"passed"`` or ``"failed"``."""
        if self.invalid is not None:
            return VERDICT_INVALID
        return VERDICT_PASSED if self.passed else VERDICT_FAILED

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable nested dict of the full result."""
        data: dict[str, Any] = {
            "passed": self.passed,
            "verdict": self.verdict,
            "message": self.message,
            "elapsed_seconds": self.elapsed_seconds,
            "condition_statuses": [cs.to_dict() for cs in self.condition_statuses],
        }
        if self.rerun_recording is not None:
            data["rerun_recording"] = self.rerun_recording
        if self.failure is not None:
            data["failure"] = self.failure.to_dict()
        if self.invalid is not None:
            data["invalid"] = self.invalid.to_dict()
        return data

    def to_json(self, **kwargs: Any) -> str:
        """Serialise to a JSON string.

        Strict JSON: ``allow_nan`` defaults to ``False``, and a float that is
        not finite anywhere in the result (a condition's details, the
        failure) is written as ``null`` rather than as ``NaN`` or
        ``Infinity``, which strict parsers (jq, ``JSON.parse``) refuse.  The
        result of a run is never lost to one: writing it does not raise.
        ``allow_nan=True`` writes them as they are.

        Args:
            **kwargs: Forwarded to :func:`json.dumps`
                (e.g. ``indent=2``, ``ensure_ascii=False``).
        """
        import json  # noqa: PLC0415

        # Any float that is not finite, at any depth, as null: a TTC or a
        # headway of inf in a condition's details would otherwise make strict
        # JSON raise at the end of a run and lose its result.  A batch's
        # summary (batch_report) writes its members from the same mapping.
        from ..json_finite import finite_json  # noqa: PLC0415

        kwargs.setdefault("ensure_ascii", False)
        kwargs.setdefault("allow_nan", False)
        data = self.to_dict()
        if not kwargs["allow_nan"]:
            data = finite_json(data)
        return json.dumps(data, **kwargs)


def _at_tick(result: ScenarioResult, elapsed: float) -> ScenarioResult:
    """*result* as a wrapper reports it on the tick *elapsed* it fires on.

    A composite condition (AND, OR, NOT, sticky) fires on the tick it is
    checked, which can be later than the tick its child's result was made:
    a :class:`~.collision.CollisionCondition` keeps its collision's result,
    and an AND holding it fires only once its other children have too
    (#2685).  The runner reads ``elapsed_seconds`` as when the run ended
    (``Failure.at``, coverage's ``failed_at``, the MetricConditions judged
    against it), so a composite's result carries the tick it fired on; the
    child's verdict, message and the rest are kept -- the message still says
    when the child's event happened.  A copy: the child's own result (a
    cached one) is not changed.
    """
    return ScenarioResult(
        passed=result.passed,
        message=result.message,
        elapsed_seconds=elapsed,
        condition_statuses=list(result.condition_statuses),
        rerun_recording=result.rerun_recording,
        failure=result.failure,
        invalid=result.invalid,
    )


class BaseCondition(ABC):
    """Abstract base class for scenario pass/fail conditions."""

    label: str
    _last_satisfied: bool
    _last_message: str

    def __init__(self, label: str) -> None:
        if not label:
            raise ValueError(
                f"{type(self).__name__}: label must not be empty. "
                "Provide a non-empty string to identify this condition."
            )
        self.label = label
        self._last_satisfied: bool = False
        self._last_message: str = ""

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Auto-wrap ``check()`` to track the latest result for UI display."""
        super().__init_subclass__(**kwargs)
        if "check" in cls.__dict__:
            original = cls.__dict__["check"]

            @functools.wraps(original)
            def _tracking_check(
                self: "BaseCondition",
                world: "carla.World",
                elapsed: float,
                _orig: Any = original,
            ) -> Optional[ScenarioResult]:
                result = _orig(self, world, elapsed)
                # Whether it fired, as the runner's own ConditionStatus says
                # of a registered condition: a fail-type child that fired (a
                # timeout, a collision) reports passed=False, and is shown
                # satisfied as the top-level status is.  A check that has not
                # fired clears the message, so a failure reported once (an
                # entity not found) is not shown after it no longer holds
                # (#2685).
                if result is not None:
                    self._last_satisfied = True
                    self._last_message = result.message
                else:
                    self._last_satisfied = False
                    self._last_message = ""
                return result

            # Set by name: a method assigned on a class is no type checker's.
            setattr(cls, "check", _tracking_check)  # noqa: B010

    @abstractmethod
    def check(self, world: "carla.World", elapsed: float) -> Optional[ScenarioResult]:
        """Check the condition.

        Args:
            world: The CARLA world instance.
            elapsed: Simulated seconds since the run began -- the world's own
                clock, not the wall clock.  A scenario's durations have to be
                the same on a fast host and a slow one, and only the simulated
                clock advances at a rate the scenario controls.

        Returns:
            A ScenarioResult if the condition is met, None otherwise.
        """
        ...

    def prepare(self, world: "carla.World") -> None:
        """Get ready to observe the run, just before its vehicles are released.

        The runner calls it once per run on every pass and fail condition,
        after the warm-up and the init phase and once the ego has spawned,
        just before the brakes that held every vehicle still come off: the
        first moment anything can move, three ticks at 20 Hz before the first
        :meth:`check` looks (the brake-release ticks, then the tick loop's
        first, after which it is checked).
        A condition that hears the world through a sensor attaches it here,
        so nothing that happens from that moment goes unheard
        (``CollisionCondition``).  A composite condition prepares its
        children.  Nothing by default.

        A condition checked outside the runner may never be prepared, so one
        that implements this still sets itself up on its first :meth:`check`
        when it was not.  :meth:`reset` and :meth:`close` undo it: the next
        run prepares it again.
        """

    def close(self) -> None:
        """Release what the condition holds in the simulator, at the run's end.

        The runner calls it once the run is over, on every pass and fail
        condition, every condition a cover item is sampled on and every
        action's trigger, before the world is reloaded.
        A condition that started a sensor listening stops and destroys it here,
        through its own handle: only that handle unsubscribes the sensor's
        stream on the client (``CollisionCondition``).  A composite condition
        closes its children.  Nothing by default; a closed condition is not
        checked again in that run, and closing one twice does nothing.

        What the run left in the condition -- a latched result, a timer, the
        collision seen -- stays readable after it for the run's report:
        :meth:`reset` clears it before the next run.
        """

    def reset(self) -> None:
        """Forget what earlier runs left, before a run begins.

        A condition a scenario registers in ``__init__`` is the same object
        on every run of it -- a retry, or a second ``run_all()``
        (:meth:`~autoware_carla_scenario.BaseScenario._reset_registrations`)
        -- so the runner resets it before each one, and that run sees it as
        it was built: a sticky condition that latched in a failed attempt
        cannot decide the retry, and a closed one can be checked again.
        A condition that keeps state between ticks clears it here, and a
        composite condition resets its children.  The default forgets the
        latest result shown in the UI.
        """
        self._last_satisfied = False
        self._last_message = ""

    def failure_category(self) -> Optional[FailureCategory]:
        """What a run this condition fails is a failure of
        (:mod:`autoware_carla_scenario.failure`), when a scenario registers it
        without saying.

        ``None`` by default: the run's failure is then
        :attr:`~FailureCategory.OTHER`.  A condition that watches one thing
        says what (a collision condition says
        :attr:`~FailureCategory.COLLISION`), and a wrapper of one condition
        says what its child does.
        """
        return None

    def get_details(self) -> dict[str, Any]:
        """Return structured details about this condition's configuration.

        Subclasses should override this to expose condition-specific
        parameters (thresholds, targets, etc.) for structured JSON logging.
        """
        return {}

    def to_summary_dict(self) -> dict[str, Any]:
        """Return a summary dict identifying this condition and its details.

        Combines ``condition_type``, ``label``, runtime status, and
        :meth:`get_details` into a single dict suitable for nesting
        inside parent conditions.
        """
        summary: dict[str, Any] = {
            "condition_type": type(self).__name__,
            "label": self.label,
            "satisfied": self._last_satisfied,
            "message": self._last_message,
        }
        summary.update(self.get_details())
        return summary
