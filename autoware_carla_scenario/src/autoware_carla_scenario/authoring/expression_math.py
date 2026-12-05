"""The arithmetic of a document's expressions: their operators and functions.

What a ``${...}`` expression's operators and functions do to numbers, and
what they refuse (a division by zero, an exponent too large, a negative
number to a fractional power, the square root of a negative number, an
``asin``/``acos`` outside -1..1, a value that is not finite), the arguments
each function takes, and how a number is written into a text.  Kept apart
from :mod:`.parameters`, which parses an expression with :mod:`ast` and
substitutes values of any type, so the static check compiles these rules;
:mod:`.parameters` walks the tree and re-exports what it uses.
"""

from __future__ import annotations

import math
from typing import Callable, Optional

__all__ = [
    "ExpressionError",
    "binary_value",
    "compare_numbers",
    "divides_by_zero",
    "finite_value",
    "format_number",
]

#: The largest exponent ``**`` takes: ``10 ** 10 ** 10`` must not hang the
#: editor, which validates on every keystroke.
_MAX_EXPONENT = 1000.0


class ExpressionError(ValueError):
    """An expression that does not parse, names something it may not, or has
    no finite value at the values it is evaluated at."""

    # Codon 0.19 raises no subclass of a built-in exception without a
    # constructor of its own (docs/typecheck.md). This one hands on what it
    # is given, so Python builds it as ValueError's would: the same args,
    # message and repr for any arguments, and the same TypeError for a
    # keyword.
    def __init__(self, *args: str, **kwargs: str) -> None:
        super().__init__(*args, **kwargs)


def format_number(value: float) -> str:
    """*value* as a ``${...}`` inside a text is replaced by: 12 significant
    digits, a whole number without a decimal point (``3``, ``-0.45``,
    ``1.5e-07``), so an integer field reads it as one."""
    text = format(float(value), ".12g")
    if text == "-0":
        return "0"
    return text


def _sqrt(value: float) -> float:
    if value < 0:
        raise ExpressionError(f"sqrt of a negative number ({format_number(value)})")
    return math.sqrt(value)


def _round(value: float, digits: float = 0) -> float:
    return float(round(value, int(digits)))


def _inverse(name: str, function: Callable[[float], float]) -> Callable[[float], float]:
    """*function* (``asin``, ``acos``), refusing a value outside [-1, 1]."""

    def inverse(value: float) -> float:
        if not -1.0 <= value <= 1.0:
            raise ExpressionError(
                f"{name} of a number outside -1..1 ({format_number(value)})"
            )
        return function(value)

    return inverse


def _arity(least: int, most: Optional[int]) -> tuple[int, Optional[int]]:
    """``(least, most)``, typed: Codon types a literal ``(1, None)`` as a
    tuple of an int and None, which no ``(1, 1)`` beside it matches."""
    return (least, most)


#: How many arguments each function takes: ``(least, most)``, ``None`` for
#: any.
_ARITY: dict[str, tuple[int, Optional[int]]] = {
    "abs": _arity(1, 1),
    "min": _arity(1, None),
    "max": _arity(1, None),
    "sqrt": _arity(1, 1),
    "round": _arity(1, 2),
    "floor": _arity(1, 1),
    "ceil": _arity(1, 1),
    "sin": _arity(1, 1),
    "cos": _arity(1, 1),
    "tan": _arity(1, 1),
    "asin": _arity(1, 1),
    "acos": _arity(1, 1),
    "atan": _arity(1, 1),
    "atan2": _arity(2, 2),
    "hypot": _arity(2, 2),
    "radians": _arity(1, 1),
    "degrees": _arity(1, 1),
}


def _arity_text(least: int, most: Optional[int]) -> str:
    if most is None:
        return f"at least {least} argument(s)"
    if least == most:
        return f"{least} argument(s)"
    return f"{least} to {most} arguments"


def divides_by_zero(symbol: str, right: float) -> bool:
    """Whether the binary operator *symbol* (``/``, ``%``) divides by a
    *right* operand of 0."""
    return symbol in ("/", "%") and right == 0


def _is_whole(value: float) -> bool:
    """``value.is_integer()``, which Codon's float lacks: a finite value with
    no fractional part."""
    return math.isfinite(value) and math.floor(value) == value


def binary_value(symbol: str, left: float, right: float, text: str) -> float:
    """*left* *symbol* *right*, for one of ``+ - * / % **`` (a division by
    zero is refused before, by :func:`divides_by_zero`).

    Raises:
        ExpressionError: Naming the expression *text*, for an exponent too
            large, 0 to a negative power, a negative number to a fractional
            power, or a result that overflows.
    """
    if symbol == "**":
        if abs(right) > _MAX_EXPONENT:
            raise ExpressionError(f"{text!r}: the exponent {right:g} is too large")
        if left == 0 and right < 0:
            raise ExpressionError(f"{text!r} divides by zero (0 ** {right:g})")
        if left < 0 and not _is_whole(right):
            raise ExpressionError(f"{text!r}: a negative number to a fractional power")
    try:
        if symbol == "+":
            return left + right
        if symbol == "-":
            return left - right
        if symbol == "*":
            return left * right
        if symbol == "/":
            return left / right
        if symbol == "%":
            return left % right
        return left**right
    except OverflowError:
        raise ExpressionError(f"{text!r} overflows") from None


def compare_numbers(symbol: str, left: float, right: float) -> bool:
    """*left* *symbol* *right*, for one of ``< <= > >= == !=``."""
    if symbol == "<":
        return left < right
    if symbol == "<=":
        return left <= right
    if symbol == ">":
        return left > right
    if symbol == ">=":
        return left >= right
    if symbol == "==":
        return left == right
    return left != right


def finite_value(value: float, text: str) -> float:
    """*value*, the expression *text*'s, when it is finite.

    Raises:
        ExpressionError: When it is infinite or NaN.
    """
    if not math.isfinite(value):
        raise ExpressionError(f"{text!r} is not finite ({value})")
    return value
