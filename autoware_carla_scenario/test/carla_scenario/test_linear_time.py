"""The linear time check of the scrub's tests (_linear_time.py, #4121), on a
fake clock: work that takes ``n`` or ``n ** 2`` seconds for an input of ``n``,
some of it slowed down as a loaded runner slows it."""

from __future__ import annotations

from collections.abc import Callable

import pytest

from ._linear_time import assert_linear_time


class _Clock:
    """A clock that only the work moves, by what it costs: ``cost(n)``
    seconds for an input of ``n``, times the next of *slowdowns* (then 1)."""

    def __init__(self, cost: Callable[[int], float], slowdowns: list[float]) -> None:
        self.now = 0.0
        self.cost = cost
        self.slowdowns = list(slowdowns)
        self.calls: list[int] = []

    def __call__(self) -> float:
        return self.now

    def work(self, n: int) -> None:
        self.calls.append(n)
        slowdown = self.slowdowns.pop(0) if self.slowdowns else 1.0
        self.now += self.cost(n) * slowdown


@pytest.mark.parametrize("growth", [4, 8, 16, 64])
def test_linear_work_passes_and_quadratic_work_fails(growth: int) -> None:
    linear = _Clock(lambda n: n, [])
    assert assert_linear_time(linear.work, 1, growth, growth=growth, timer=linear) == (
        1.0,
        growth,
    )
    quadratic = _Clock(lambda n: n**2, [])
    with pytest.raises(AssertionError, match=f"{growth} times the input took"):
        assert_linear_time(quadratic.work, 1, growth, growth=growth, timer=quadratic)


def test_quadratic_work_small_next_to_linear_work_on_the_small_input_fails() -> None:
    """The quadratic part a tenth of the linear one on the small input, and
    so 1.6 times it on the large one: 16 times the input takes 37.8 times as
    long, less than the regressions of the scrub's tests do."""
    clock = _Clock(lambda n: n + 0.1 * n * n / 16, [])
    with pytest.raises(AssertionError, match=r"took 37\.8 times"):
        assert_linear_time(clock.work, 16, 256, growth=16, timer=clock)


def test_the_small_and_the_large_input_are_timed_in_turns() -> None:
    clock = _Clock(lambda n: n, [])
    assert_linear_time(clock.work, 1, 16, growth=16, rounds=4, timer=clock)
    assert clock.calls == [1, 16, 16, 1, 1, 16, 16, 1]


def test_a_load_that_comes_and_goes_is_left_out() -> None:
    """The work slowed down five times, then three, as other workers start
    and stop, passes; a slowdown of the large input in every round does
    not, as quadratic work does not."""
    clock = _Clock(lambda n: n, [1.0, 5.0, 3.0, 1.0, 1.0, 1.0])
    assert assert_linear_time(clock.work, 1, 16, growth=16, timer=clock) == (1, 16)
    slowed = _Clock(lambda n: n, [1.0, 5.0, 5.0, 1.0, 1.0, 5.0])
    with pytest.raises(AssertionError, match=r"took 80\.0 times"):
        assert_linear_time(slowed.work, 1, 16, growth=16, timer=slowed)


def test_a_quick_large_input_passes_and_a_bound_of_its_own_is_kept() -> None:
    quick = _Clock(lambda n: 1e-6 * n**2, [])
    assert_linear_time(quick.work, 1, 16, growth=16, timer=quick)
    with pytest.raises(AssertionError, match=r"not under 4\.0 times"):
        clock = _Clock(lambda n: 1.0 if n == 1 else 5.0, [])
        assert_linear_time(clock.work, 1, 2, growth=128, bound=4, timer=clock)
    with pytest.raises(AssertionError, match=r"^unit: "):
        quadratic = _Clock(lambda n: n**2, [])
        assert_linear_time(
            quadratic.work, 1, 16, growth=16, timer=quadratic, label="unit"
        )
