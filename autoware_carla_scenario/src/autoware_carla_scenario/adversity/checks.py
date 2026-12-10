"""The checks an adversity's settings make of their fields (#2318).

Shared by :mod:`.avoidance`, :mod:`.construction`, :mod:`.idm`, :mod:`.nade`
and :mod:`.triggers`, which refuse a field's value with these words.
"""

from __future__ import annotations

import math
import numbers
from typing import Any

from ..value_text import shown

__all__ = ["check_bool", "check_non_negative", "check_number", "check_positive"]


def check_number(name: str, value: Any) -> float:
    """*value* as a float, refusing a bool and what is not a number (#3286).

    ``True`` would read as 1, ``"1"`` is text, and ``None`` would raise a
    ``TypeError`` that names no field.
    """
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a number, not {shown(value)}")
    try:
        return float(value)
    except OverflowError:  # an int past a float's range
        raise ValueError(f"{name} must be finite, not {shown(value)}") from None


def check_non_negative(name: str, value: float) -> None:
    """Refuse *value* for the field *name* unless it is finite and >= 0."""
    number = check_number(name, value)
    if not math.isfinite(number) or number < 0.0:
        raise ValueError(f"{name} must be finite and not negative, not {value}")


def check_positive(name: str, value: float) -> None:
    """Refuse *value* for the field *name* unless it is finite and > 0."""
    number = check_number(name, value)
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be finite and positive, not {value}")


def check_bool(name: str, value: bool) -> None:
    """Refuse *value* for the field *name* unless it is True or False.

    ``"false"`` would read as true (#3286).
    """
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be True or False, not {shown(value)}")
