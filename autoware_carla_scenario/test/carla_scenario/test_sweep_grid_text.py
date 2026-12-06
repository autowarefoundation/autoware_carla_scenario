"""How a sweep's grid writes a case (``sweeper.grid_text``).

The ``_OLD_*`` constants and ``_old_number_text()`` below are
``sweeper/grid.py``'s ``CASE_TAGS_KEY``, ``TAG_PATTERN`` and
``number_text()`` as they were before they moved into the library check,
copied verbatim but for their names.  What ``sweeper.grid`` has now must do
the same: return the same value, of the same type, or raise the same
exception with the same message.
"""

from __future__ import annotations

import math
import random
import re
from typing import Any, Callable

import pytest

from autoware_carla_scenario.sweeper import grid, grid_text

# -- the oracles: sweeper/grid.py as it was ------------------------------------

_OLD_CASE_TAGS_KEY = "scenario.case_tags"
_OLD_TAG_PATTERN = re.compile(r"^[a-z0-9_]+$")


def _old_number_text(value: float) -> str:
    """*value* as an override writes it: a whole number without a decimal
    point; else rounded to 1e-9, as a drawn value is."""
    rounded = round(float(value), 9)
    if math.isfinite(rounded) and rounded.is_integer():
        return str(int(rounded))
    return repr(rounded)


# -- examples ------------------------------------------------------------------


def test_grid_re_exports_the_checked_helpers() -> None:
    assert grid.number_text is grid_text.number_text
    assert grid.TAG_PATTERN is grid_text.TAG_PATTERN
    assert grid.CASE_TAGS_KEY == grid_text.CASE_TAGS_KEY == _OLD_CASE_TAGS_KEY
    assert grid_text.TAG_PATTERN.pattern == _OLD_TAG_PATTERN.pattern
    assert grid_text.TAG_PATTERN.flags == _OLD_TAG_PATTERN.flags


@pytest.mark.parametrize(
    ("value", "text"),
    [
        (3, "3"),
        (3.0, "3"),
        (-0.0, "0"),
        (2.5, "2.5"),
        (0.1 + 0.2, "0.3"),
        (1.0000000001, "1"),
        (1.23456789012, "1.23456789"),
        (True, "1"),
        (10**20 + 1, "100000000000000000000"),
        (float("inf"), "inf"),
        (float("-inf"), "-inf"),
        (float("nan"), "nan"),
    ],
)
def test_number_text(value: float, text: str) -> None:
    assert grid_text.number_text(value) == text


def test_number_text_refuses_an_int_too_large_for_a_float() -> None:
    with pytest.raises(OverflowError):
        grid_text.number_text(10**400)


@pytest.mark.parametrize(
    ("name", "valid"),
    [("standard", True), ("a_1", True), ("", False), ("Std", False), ("a-b", False)],
)
def test_tag_pattern(name: str, valid: bool) -> None:
    assert bool(grid_text.TAG_PATTERN.fullmatch(name)) is valid


# -- the differential check ----------------------------------------------------


def _outcome(call: Callable[[], Any]) -> tuple[Any, ...]:
    try:
        result = call()
    except Exception as error:  # noqa: BLE001 -- compared, not handled
        return ("raised", type(error), str(error))
    return ("returned", repr(result), type(result))


_NUMBER_EDGES: list[Any] = [
    0,
    -1,
    True,
    False,
    2**53 + 1,
    10**308,
    10**309,
    10**400,
    0.0,
    -0.0,
    0.5,
    0.0000000005,
    0.0000000015,
    -0.0000000005,
    0.9999999995,
    1e300,
    1.7976931348623157e308,
    5e-324,
    4503599627370496.5,
    float("inf"),
    float("-inf"),
    float("nan"),
    "1.5",
    " 2 ",
    "inf",
    "abc",
    None,
    [],
    b"1",
    complex(1, 0),
]

_NAME_PIECES = [*"abcxyz019_-.AZ ", "\u00e9", "\u0661", "\u212a", "\n", "\t"]


def test_the_helpers_do_what_the_old_code_did() -> None:
    rng = random.Random(3010)
    numbers: list[Any] = list(_NUMBER_EDGES)
    for _ in range(4000):
        digits = rng.randint(0, 400)
        numbers.append(rng.randint(-(10**digits), 10**digits))
        numbers.append(rng.uniform(-1e6, 1e6))
        numbers.append(round(rng.uniform(-1e3, 1e3), rng.randint(0, 12)))
        numbers.append(rng.randint(-(10**6), 10**6) + rng.choice([-1, 1]) * 1e-10)
        numbers.append(float(rng.randint(-(10**18), 10**18)))
        numbers.append(math.ldexp(rng.random(), rng.randint(-1100, 1023)))
    for value in numbers:
        assert _outcome(lambda: grid.number_text(value)) == _outcome(
            lambda: _old_number_text(value)
        ), value

    names = ["", "_", "a" * 300]
    for _ in range(3000):
        names.append(
            "".join(rng.choice(_NAME_PIECES) for _ in range(rng.randint(0, 8)))
        )
    for name in names:
        assert bool(grid.TAG_PATTERN.fullmatch(name)) == bool(
            _OLD_TAG_PATTERN.fullmatch(name)
        ), name
