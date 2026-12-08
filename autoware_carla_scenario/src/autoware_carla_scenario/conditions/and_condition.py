"""AND composite condition that requires all child conditions to pass."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, List, Optional, Sequence

from .base import BaseCondition, ScenarioResult, _at_tick, refuse_post_run

if TYPE_CHECKING:
    import typesafe_carla.carla as carla


class AndCondition(BaseCondition):
    """Composite condition that requires ALL child conditions to be satisfied.

    Every child is checked on every tick, whatever the others return, so a
    stateful child (:class:`PersistentCondition`, :class:`StickyCondition`, a
    condition that tracks progress) sees every tick and the verdict does not
    depend on the order of the children.  The results are then combined:

    - If any child returns ``None`` (has not fired), return ``None``.
    - Otherwise, if any child returns ``passed=False``, return the first such
      failure, in the order the children were given.
    - If all children return ``passed=True``, return a combined pass result.

    The AND fires only once every child has: a pending child holds back a
    failing one, as it holds back a passing one.  A failure is what a fail
    condition (:class:`TimeoutCondition`, :class:`CollisionCondition`)
    returns when it fires, and the runner and an action both treat any
    non-``None`` result as the condition having fired.  So, as a fail
    condition, an AND of an :class:`ElapsedTimeCondition` of 10 s and a
    :class:`CollisionCondition` does not fail the run before 10 s, and an AND
    holding a timeout fires only when its other children have fired too.

    Since every child is checked, a :class:`StickyCondition` latches on the
    tick its child first fires, whatever the others do.  An AND of sticky
    children therefore says that each state was visited, in any order; to
    require one before another, latch the later one on the earlier:
    ``StickyCondition(AndCondition([StickyCondition(a), b]))`` fires once
    ``b`` holds after (or on the same tick as) ``a`` first did.

    The AND's result carries the tick it fires on (``elapsed_seconds``), like
    every composite's: a child's failure is handed on with its message, which
    still says when the child's event happened -- a collision at 3 s under an
    AND that fires at 10 s fails the run at 10 s (#2685).

    Args:
        conditions: Child conditions to evaluate.  Must contain at least 2.
    """

    # Declared for the static check (docs/typecheck.md).
    _conditions: Sequence[BaseCondition]

    def __init__(
        self, conditions: Sequence[BaseCondition], *, label: str | None = None
    ) -> None:
        if len(conditions) < 2:
            raise ValueError("AndCondition requires at least 2 conditions")
        for condition in conditions:
            refuse_post_run(condition, "AndCondition")
        auto_label = " AND ".join(c.label for c in conditions)
        super().__init__(label=label if label is not None else auto_label)
        self._conditions: Sequence[BaseCondition] = conditions

    def prepare(self, world: "carla.World") -> None:
        """Prepare every child (:meth:`BaseCondition.prepare`)."""
        for condition in self._conditions:
            condition.prepare(world)

    def close(self) -> None:
        """Close every child (:meth:`BaseCondition.close`)."""
        for condition in self._conditions:
            condition.close()

    def reset(self) -> None:
        """Reset every child (:meth:`BaseCondition.reset`)."""
        super().reset()
        for condition in self._conditions:
            condition.reset()

    def get_details(self) -> dict[str, Any]:
        return {
            "operator": "AND",
            "children": [c.to_summary_dict() for c in self._conditions],
        }

    def check(self, world: "carla.World", elapsed: float) -> Optional[ScenarioResult]:
        """Check all child conditions with AND logic.

        Args:
            world: The CARLA world instance.
            elapsed: Elapsed time in seconds since the scenario started.

        Returns:
            ``None`` if any child is still pending, otherwise the first
            child's failure (``passed=False``, stamped with *elapsed*) if any
            child failed, or a combined ``passed=True`` result if all
            children passed.
        """
        # Check every child before combining: stopping at the first pending
        # child would leave the later ones unchecked this tick (#663).
        messages: List[str] = []
        failure: Optional[ScenarioResult] = None
        pending = False
        for condition in self._conditions:
            result = condition.check(world, elapsed)
            if result is None:
                pending = True
            elif not result.passed:
                if failure is None:
                    failure = result
            else:
                messages.append(result.message)
        # Pending first: the AND has not fired until every child has, and a
        # failure is a firing (a timeout, a collision), not a veto.
        if pending:
            return None
        if failure is not None:
            # On this tick, not the child's: a collision the child kept from
            # earlier fails the run when the AND fires (#2685).
            return _at_tick(failure, elapsed)
        return ScenarioResult(
            passed=True,
            message=" AND ".join(messages),
            elapsed_seconds=elapsed,
        )
