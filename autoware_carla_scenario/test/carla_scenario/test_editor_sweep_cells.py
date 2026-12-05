"""The cells of the inspector's sweep tables (``editor.sweep_cells``).

The ``_old_*`` oracles below are ``editor/parameter_fields.py``'s
``_number_text()``, ``_values()`` and ``_unique_key()`` as they were before
they moved into the library check, copied verbatim but for their names.
What ``editor.parameter_fields`` has now must do the same: return the same
value, of the same types, or raise the same exception with the same message.
"""

from __future__ import annotations

import math
import random
import re
from typing import Any, Callable

import pytest

from autoware_carla_scenario.editor import parameter_fields, sweep_cells

# -- the oracles: editor/parameter_fields.py as it was -------------------------


def _old_number_text(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else repr(float(value))


def _old_values(text: Any, row: int) -> list[float]:
    """A row's comma-separated values as numbers.

    Raises:
        ValueError: Naming the row, for a value that is no finite number.
    """
    values: list[float] = []
    for cell in re.split(r"[\s,]+", str(text or "").strip()):
        if not cell:
            continue
        try:
            number = float(cell)
        except ValueError:
            raise ValueError(f"Values row {row}: {cell!r} is not a number") from None
        if not math.isfinite(number):
            raise ValueError(f"Values row {row}: {cell!r} is not a finite number")
        values.append(number)
    return values


def _old_unique_key(
    seen: dict[str, int], key: str, row: int, table: str, noun: str
) -> None:
    """Record that row *row* of the *table* rows names *key*; refuse a
    second row naming it (a blank one too), which would replace the first
    in the sweep's mapping without a word (#2877)."""
    first = seen.get(key)
    if first is not None:
        named = f"the {noun} {key!r}" if key else f"no {noun}"
        hint = (
            f"name the {noun} of each row (a row added names none until then)"
            if not key
            else f"give each row its own {noun}"
        )
        raise ValueError(f"{table} rows {first} and {row} both name {named}: {hint}")
    seen[key] = row


# -- examples ------------------------------------------------------------------


def test_parameter_fields_re_exports_the_checked_helpers() -> None:
    assert parameter_fields._number_text is sweep_cells.number_text
    assert parameter_fields._unique_key is sweep_cells.unique_key


@pytest.mark.parametrize(
    ("value", "text"),
    [
        (3, "3"),
        (3.0, "3"),
        (-0.0, "0"),
        (2.5, "2.5"),
        (True, "1"),
        (10**20 + 1, "100000000000000000001"),
        (float("inf"), "inf"),
        (float("nan"), "nan"),
    ],
)
def test_number_text(value: float, text: str) -> None:
    assert sweep_cells.number_text(value) == text


def test_number_text_refuses_an_int_too_large_for_a_float() -> None:
    with pytest.raises(OverflowError):
        sweep_cells.number_text(10**400)


def test_parse_values_splits_at_commas_and_spaces() -> None:
    assert sweep_cells.parse_values(" 1, 2.5\t3,,\u00a04 ", 1) == [1.0, 2.5, 3.0, 4.0]
    assert sweep_cells.parse_values("", 1) == []


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("1, a", "Values row 2: 'a' is not a number"),
        ("inf", "Values row 2: 'inf' is not a finite number"),
        ("1e400", "Values row 2: '1e400' is not a finite number"),
    ],
)
def test_parse_values_names_the_row(text: str, message: str) -> None:
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        sweep_cells.parse_values(text, 2)


def test_values_reads_any_cell_as_text() -> None:
    assert parameter_fields._values(None, 1) == []
    assert parameter_fields._values(0, 1) == []
    assert parameter_fields._values(7, 1) == [7.0]


def test_unique_key_refuses_a_second_row() -> None:
    seen: dict[str, int] = {}
    sweep_cells.unique_key(seen, "speed", 1, "Values", "parameter")
    assert seen == {"speed": 1}
    with pytest.raises(ValueError, match="Values rows 1 and 3 both name the "):
        sweep_cells.unique_key(seen, "speed", 3, "Values", "parameter")
    sweep_cells.unique_key(seen, "", 4, "Tags", "tag")
    with pytest.raises(ValueError, match="Tags rows 4 and 5 both name no tag: name"):
        sweep_cells.unique_key(seen, "", 5, "Tags", "tag")


# -- the differential check ----------------------------------------------------


def _outcome(call: Callable[[], Any]) -> tuple[Any, ...]:
    try:
        result = call()
    except Exception as error:  # noqa: BLE001 -- compared, not handled
        return ("raised", type(error), str(error))
    kinds = [type(item) for item in result] if isinstance(result, list) else None
    return ("returned", repr(result), type(result), kinds)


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
    1e300,
    5e-324,
    4503599627370496.5,
    float("inf"),
    float("-inf"),
    float("nan"),
]

_PIECES = [
    *"0123456789.,+-eE _\t\n",
    "inf",
    "nan",
    "Infinity",
    "1e400",
    "0x1",
    "1_000",
    "abc",
    "\u00a0",
    "\u2003",
    "\u3000",
    "\u2028",
    "\u0661\u0662",
    "\u00b2",
]


def _recorded(
    unique_key: Callable[[dict[str, int], str, int, str, str], None],
    seen: dict[str, int],
    key: str,
    row: int,
    table: str,
    noun: str,
) -> list[tuple[str, int]]:
    """Call *unique_key*, then return what *seen* records."""
    unique_key(seen, key, row, table, noun)
    return sorted(seen.items())


def test_the_helpers_do_what_the_old_code_did() -> None:
    rng = random.Random(2877)
    numbers: list[Any] = list(_NUMBER_EDGES)
    for _ in range(3000):
        digits = rng.randint(0, 400)
        numbers.append(rng.randint(-(10**digits), 10**digits))
        numbers.append(rng.uniform(-1e6, 1e6))
        numbers.append(float(rng.randint(-(10**18), 10**18)))
        numbers.append(math.ldexp(rng.random(), rng.randint(-1100, 1023)))
    for value in numbers:
        assert _outcome(lambda: parameter_fields._number_text(value)) == _outcome(
            lambda: _old_number_text(value)
        ), value

    cells: list[Any] = [None, "", 0, 0.0, False, True, 7, 1.5, [], (1, 2), b"1"]
    for _ in range(5000):
        cells.append("".join(rng.choice(_PIECES) for _ in range(rng.randint(0, 12))))
    for cell in cells:
        row = rng.randint(-3, 40)
        assert _outcome(lambda: parameter_fields._values(cell, row)) == _outcome(
            lambda: _old_values(cell, row)
        ), cell

    keys = ["", "a", "speed", "x'y", "\u00e9"]
    for _ in range(2000):
        new_seen: dict[str, int] = {}
        old_seen: dict[str, int] = {}
        for _ in range(rng.randint(1, 5)):
            key, row = rng.choice(keys), rng.randint(0, 9)
            table = rng.choice(["Values", "Derived", "Tags"])
            noun = rng.choice(["parameter", "tag"])
            new = _outcome(
                lambda: _recorded(
                    parameter_fields._unique_key, new_seen, key, row, table, noun
                )
            )
            old = _outcome(
                lambda: _recorded(_old_unique_key, old_seen, key, row, table, noun)
            )
            assert new == old
            assert new_seen == old_seen
            if new[0] == "raised":
                break
