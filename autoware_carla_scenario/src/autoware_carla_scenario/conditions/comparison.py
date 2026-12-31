"""Shared comparison rule for condition evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import Any

from ..enum_settings import enum_setting
from ..number_settings import is_finite
from ..value_text import shown


class ComparisonRule(Enum):
    """Comparison operator for condition evaluation.

    Attributes:
        GREATER_THAN: Value must be strictly greater than the threshold.
        LESS_THAN: Value must be strictly less than the threshold.
        EQUAL_TO: Value must be approximately equal (within tolerance).
        GREATER_THAN_OR_EQUAL: Value must be greater than or equal.
        LESS_THAN_OR_EQUAL: Value must be less than or equal.
    """

    GREATER_THAN = auto()
    LESS_THAN = auto()
    EQUAL_TO = auto()
    GREATER_THAN_OR_EQUAL = auto()
    LESS_THAN_OR_EQUAL = auto()

    @property
    def text(self) -> str:
        """Return the operator as it reads inside a result message."""
        return self.name.lower().replace("_", " ")


def compare(
    actual: float, rule: ComparisonRule, value: float, tolerance: float = 1e-6
) -> bool:
    """Return ``True`` if *actual* satisfies *rule* against *value*.

    Args:
        actual: The measured value.
        rule: The comparison operator.
        value: The threshold to compare against.
        tolerance: Tolerance for :attr:`ComparisonRule.EQUAL_TO`.

    Returns:
        Whether the comparison is satisfied.

    Raises:
        ValueError: If *rule* is not a known :class:`ComparisonRule` member.
    """
    if rule == ComparisonRule.GREATER_THAN:
        return actual > value
    if rule == ComparisonRule.LESS_THAN:
        return actual < value
    if rule == ComparisonRule.EQUAL_TO:
        return abs(actual - value) <= tolerance
    if rule == ComparisonRule.GREATER_THAN_OR_EQUAL:
        return actual >= value
    if rule == ComparisonRule.LESS_THAN_OR_EQUAL:
        return actual <= value
    raise ValueError(f"Unknown comparison rule: {rule}")


@dataclass(frozen=True)
class ScalarComparisonRule:
    """A comparison rule applied to a named scalar field (e.g. 's', 't').

    Attributes:
        field: Name of the scalar to compare ('s' or 't').
        rule: The comparison operator.
        value: The threshold value.
        tolerance: Tolerance for EQUAL_TO comparisons.

    Raises:
        ValueError: A value that is not finite, or a tolerance that is
            negative or not finite.
    """

    field: str
    rule: ComparisonRule
    value: float
    tolerance: float = 1e-6

    def __post_init__(self) -> None:
        # A name as text ("LESS_THAN") failed only on the first check (#3292).
        object.__setattr__(
            self, "rule", enum_setting(f"{self.field}: rule", ComparisonRule, self.rule)
        )
        # NaN fails every comparison, so a NaN value or tolerance would make
        # the rule never hold and the condition never fire (#1327).
        # A bool would pass as 0 or 1 (#3183).
        if isinstance(self.value, bool) or isinstance(self.tolerance, bool):
            raise ValueError(
                f"{self.field}: value and tolerance must be numbers, not bools"
            )
        # An int too large for a float (10**400) is not finite either: it is
        # refused as an infinity is, not with an OverflowError (#4574).
        if not is_finite(self.value):
            raise ValueError(
                f"{self.field}: value must be finite, got {shown(self.value)}"
            )
        if not is_finite(self.tolerance) or self.tolerance < 0:
            raise ValueError(
                f"{self.field}: tolerance must be non-negative and finite, "
                f"got {shown(self.tolerance)}"
            )

    def satisfied(self, actual: float) -> bool:
        """Return True if *actual* satisfies this rule."""
        return compare(actual, self.rule, self.value, self.tolerance)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable dict representation."""
        return {
            "field": self.field,
            "rule": self.rule.name,
            "value": self.value,
            # An EQUAL_TO rule holds within this band of the value.
            "tolerance": self.tolerance,
        }
