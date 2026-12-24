"""Check that some work takes linear time, not quadratic, by timing it on a
small input and on one ``growth`` times as large (#4121).

Such a check used to time the small input, then the large one, by the wall
clock.  Under ``pytest -n auto`` the other workers load the machine
unevenly: the small input could run on an idle core and the large one while
every core was busy, and a linear scrub took 44 times as long for 16 times
the input, over a bound of 32.

So :func:`assert_linear_time` times the work in the CPU time of this process
(:func:`time.process_time`), which leaves out the time other processes run
in its place; it times the two inputs in turns, small and large in each
round, the order swapped every round, so that both see the same load; and it
keeps the best time of each, so that a moment of more load is left out.
With 12 processes on 4 cores a linear scrub's 16 times the input took 17 to
19.5 times as long so (9 to 29 times by the wall clock, one after the
other).

Its default bound, twice ``growth``, is still below what a quadratic
regression takes: not ``growth ** 2`` times as long when the quadratic part
of the work is small next to the linear part on the small input, but about
3.5 times ``growth`` for those the scrub's tests were written for (a cursor
over the filtered spans started again for each value, 57 times as long for
16 times the input; the end of a line searched for from each value, "about
60 times").  A test whose work does not grow with its input's size passes a
``bound`` of its own.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import TypeVar

T = TypeVar("T")


def assert_linear_time(
    work: Callable[[T], object],
    small: T,
    large: T,
    *,
    growth: float,
    bound: float | None = None,
    floor_s: float = 0.5,
    rounds: int = 3,
    timer: Callable[[], float] = time.process_time,
    label: str = "",
) -> tuple[float, float]:
    """Assert that ``work(large)`` takes less than *bound* (by default
    twice *growth*) times as long as ``work(small)``, *large* being *growth*
    times the size of *small*.

    Each is timed by *timer* *rounds* times, in turns, and its best time
    kept.  A large input done in under *floor_s* seconds passes whatever the
    ratio: too quick to tell linear from quadratic.  *label* starts the
    failure's message.  Returns the two best times."""
    if bound is None:
        bound = 2 * growth
    best_small = best_large = float("inf")
    for round_ in range(rounds):
        order = ((small, True), (large, False))
        for argument, is_small in order if round_ % 2 == 0 else order[::-1]:
            start = timer()
            work(argument)
            seconds = timer() - start
            if is_small:
                best_small = min(best_small, seconds)
            else:
                best_large = min(best_large, seconds)
    assert best_large < max(bound * best_small, floor_s), (
        f"{label + ': ' if label else ''}{growth:g} times the input took "
        f"{best_large / max(best_small, 1e-9):.1f} times "
        f"as long ({best_small:.4f} s, then {best_large:.4f} s), not under "
        f"{bound:.1f} times"
    )
    return best_small, best_large
