"""The cells of the inspector's sweep tables: a Values row's numbers, how a
number is shown in one, and the key each row of a table must name alone.

Kept apart from :mod:`.parameter_fields` (which reads authoring.registry's
:class:`FieldSpec` and turns records of mixed value types into a document's
sweep) so the library check compiles it; :mod:`.parameter_fields` re-exports
what it uses.
"""

from __future__ import annotations

import math
import re

__all__ = [
    "number_text",
    "parse_values",
    "unique_key",
]


def _is_whole(value: float) -> bool:
    """``value.is_integer()``, which Codon's float lacks: a finite value with
    no fractional part."""
    return math.isfinite(value) and math.floor(value) == value


def number_text(value: float) -> str:
    """*value* as a Values cell shows it: a whole number without a decimal
    point, else its repr as a float."""
    return str(int(value)) if _is_whole(float(value)) else repr(float(value))


def parse_values(text: str, row: int) -> list[float]:
    """A row's comma-separated values *text* as numbers.

    Raises:
        ValueError: Naming the row, for a value that is no finite number.
    """
    values: list[float] = []
    for cell in re.split(r"[\s,]+", text.strip()):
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


def unique_key(seen: dict[str, int], key: str, row: int, table: str, noun: str) -> None:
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
