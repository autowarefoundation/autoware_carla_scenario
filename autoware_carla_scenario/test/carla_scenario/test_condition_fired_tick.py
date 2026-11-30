"""Regression tests for #2685: when a composite fires, and what the UI shows.

- A composite (AND, OR, NOT, sticky) reports the tick it fires on as its
  result's ``elapsed_seconds``, not the time a child's result carries from
  earlier (a collision the child keeps), while keeping the child's message.
- A nested condition's ``satisfied`` in ``to_summary_dict()`` says whether it
  fired, as the runner's top-level ``ConditionStatus`` does, and a message a
  condition reported once is cleared when it no longer fires.
"""

from __future__ import annotations

from typing import Optional

import pytest

from autoware_carla_scenario import (
    AndCondition,
    BaseCondition,
    NotCondition,
    OrCondition,
    ScenarioResult,
    StickyCondition,
    TimeoutCondition,
)


class _Kept(BaseCondition):
    """Like a CollisionCondition: fails at *at* and keeps that result."""

    def __init__(self, at: float, *, passed: bool = False, label: str = "kept"):
        super().__init__(label=label)
        self._at = at
        self._passed = passed
        self._result: Optional[ScenarioResult] = None

    def check(self, world: object, elapsed: float) -> Optional[ScenarioResult]:
        if self._result is None and elapsed >= self._at:
            self._result = ScenarioResult(
                passed=self._passed,
                message=f"collided at {elapsed:.2f}s",
                elapsed_seconds=elapsed,
            )
        return self._result


class _Scripted(BaseCondition):
    """Return the result scripted for a tick, ``None`` for any other."""

    def __init__(self, results: dict[float, bool], label: str = "scripted"):
        super().__init__(label=label)
        self._results = results

    def check(self, world: object, elapsed: float) -> Optional[ScenarioResult]:
        if elapsed not in self._results:
            return None
        return ScenarioResult(
            passed=self._results[elapsed],
            message=f"{self.label} at {elapsed:.2f}s",
            elapsed_seconds=elapsed,
        )


def _run(
    condition: BaseCondition, ticks: list[float]
) -> list[Optional[ScenarioResult]]:
    return [condition.check(None, t) for t in ticks]  # type: ignore[arg-type]


class TestCompositesFireOnTheirTick:
    def test_an_and_fails_when_it_fires_not_when_its_child_did(self) -> None:
        """The AndCondition docstring's own example: a collision at 3 s
        under an AND gated on 10 s fails the run at 10 s."""
        collision = _Kept(3.0)
        gate = _Scripted({t: True for t in (10.0, 11.0)}, label="gate")
        cond = AndCondition([gate, collision])

        out = _run(cond, [1.0, 3.0, 5.0, 10.0])

        assert out[:3] == [None, None, None]
        fired = out[3]
        assert fired is not None and fired.passed is False
        assert fired.elapsed_seconds == pytest.approx(10.0)
        # The child's message, which says when the collision happened.
        assert fired.message == "collided at 3.00s"
        # The child's own (kept) result is not changed.
        kept = collision.check(None, 11.0)  # type: ignore[arg-type]
        assert kept is not None and kept.elapsed_seconds == pytest.approx(3.0)

    def test_a_not_fires_on_its_tick(self) -> None:
        cond = NotCondition(_Kept(3.0))

        out = _run(cond, [3.0, 7.0])

        assert out[1] is not None and out[1].passed is True
        assert out[1].elapsed_seconds == pytest.approx(7.0)
        assert out[1].message == "NOT(collided at 3.00s)"

    def test_an_or_fires_on_its_tick(self) -> None:
        cond = OrCondition([_Scripted({}, label="never"), _Kept(3.0)])

        out = _run(cond, [3.0, 7.0])

        assert out[1] is not None
        assert out[1].elapsed_seconds == pytest.approx(7.0)
        assert out[1].message == "collided at 3.00s"

    def test_a_sticky_returns_its_latch_on_the_tick(self) -> None:
        cond = StickyCondition(_Scripted({2.0: True}, label="visited"))

        out = _run(cond, [2.0, 6.0])

        assert out[0] is not None and out[0].elapsed_seconds == pytest.approx(2.0)
        assert out[1] is not None and out[1].passed is True
        assert out[1].elapsed_seconds == pytest.approx(6.0)
        assert out[1].message == "visited at 2.00s"

    def test_nested_composites_report_the_outer_tick(self) -> None:
        cond = AndCondition(
            [
                _Scripted({9.0: True}, label="gate"),
                OrCondition([_Scripted({}, label="never"), _Kept(1.0)]),
            ]
        )

        out = _run(cond, [1.0, 9.0])

        assert out[1] is not None and out[1].passed is False
        assert out[1].elapsed_seconds == pytest.approx(9.0)


class TestNestedStatus:
    def test_a_fail_type_child_that_fired_is_satisfied(self) -> None:
        """``OrCondition([Timeout(99), Timeout(5)])`` firing at 5 s shows the
        timeout that fired as satisfied, as its top-level status would be."""
        late = TimeoutCondition(99.0, label="late")
        early = TimeoutCondition(5.0, label="early")
        cond = OrCondition([late, early])

        fired = cond.check(None, 5.0)  # type: ignore[arg-type]

        assert fired is not None and fired.passed is False
        summary = cond.to_summary_dict()
        assert summary["satisfied"] is True
        children = {c["label"]: c for c in summary["children"]}
        assert children["early"]["satisfied"] is True
        assert children["early"]["message"] == fired.message
        assert children["late"]["satisfied"] is False
        assert children["late"]["message"] == ""

    def test_a_failure_no_longer_reported_clears_its_message(self) -> None:
        """An entity not found at 1 s and present at 2 s: the message from
        1 s is not shown at 2 s."""
        missing = _Scripted({1.0: False}, label="missing")
        cond = NotCondition(missing)

        _run(cond, [1.0])
        child = cond.to_summary_dict()["child"]
        assert child["satisfied"] is True
        assert child["message"] == "missing at 1.00s"

        _run(cond, [2.0])
        child = cond.to_summary_dict()["child"]
        assert child["satisfied"] is False
        assert child["message"] == ""
        assert cond.to_summary_dict()["message"] == ""
