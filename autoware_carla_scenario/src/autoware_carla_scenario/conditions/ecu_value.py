"""ECU value condition: what an ECU under test, or a virtual one, says."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Optional, Union

from ..constants import EGO_ROLE_NAME
from ..entity_role import EntityRole
from ..enum_settings import enum_setting
from ..hils.values import EcuValue, ecu_value
from .base import BaseCondition, ScenarioResult
from .comparison import ComparisonRule, compare
from ..number_settings import is_finite

if TYPE_CHECKING:
    import typesafe_carla.carla as carla

logger = logging.getLogger(__name__)

__all__ = ["EcuValueCondition"]


class EcuValueCondition(BaseCondition):
    """Satisfied when a field of an ECU's message meets a rule, for a HILS ego
    (``ego.entity=hils``, docs/hils.md).

    For a **virtual ECU** the message is the ECU and its fields are the
    variables of its model -- inputs, outputs, and its active state
    (``state``, and ``state.Name`` for a state with states inside).  For a
    real one it is a message it sends, by the names of the device's codec:
    the newest received in this scenario.

    It does not hold while nothing has been received, nor on any other ego
    (logged once).  An ECU or device there is none of ends the run with the
    bridge's error.

    Args:
        message: The virtual ECU, or the message, by name.
        field: The variable, or the message's field.
        value: What it is compared with: a number, a boolean, or text (a
            state, an enumeration's item). The text ``true``, ``false`` or a
            number is read as such.
        rule: Comparison operator; text only takes ``EQUAL_TO`` (default).
        device: The bridge configuration's device; ``None`` for the one whose
            virtual ECU *message* is.
        tolerance: Tolerance for :attr:`ComparisonRule.EQUAL_TO`.
        entity_name: ``role_name`` of the HILS ego.
        label: Human-readable identifier.

    Raises:
        ValueError: *message* or *field* names nothing, *value* is no value or
            is text with another rule than ``EQUAL_TO``, or *tolerance* is
            negative or not finite.
    """

    # Declared for the static check (docs/typecheck.md).
    _message: str
    _field: str
    _value: EcuValue
    _rule: ComparisonRule
    _device: Optional[str]
    _tolerance: float
    _entity_name: str
    _last: Optional[EcuValue]
    _reported: bool

    def __init__(
        self,
        message: str,
        field: str,
        value: EcuValue,
        rule: ComparisonRule = ComparisonRule.EQUAL_TO,
        device: Optional[str] = None,
        tolerance: float = 1e-6,
        entity_name: Union[EntityRole, str, None] = None,
        *,
        label: str,
    ) -> None:
        super().__init__(label=label)
        for key, name in (("message", message), ("field", field)):
            if not str(name).strip():
                raise ValueError(f"EcuValueCondition: {key} names nothing")
        if isinstance(tolerance, bool) or not is_finite(tolerance) or tolerance < 0:
            raise ValueError("tolerance must be non-negative and finite")
        self._message = str(message).strip()
        self._field = str(field).strip()
        self._value = ecu_value(value, "EcuValueCondition: value")
        self._rule = enum_setting("rule", ComparisonRule, rule)
        if isinstance(self._value, str) and self._rule is not ComparisonRule.EQUAL_TO:
            raise ValueError(
                f"EcuValueCondition: {self._value!r} is text, which only the rule "
                "EQUAL_TO compares"
            )
        self._device = device if device else None
        self._tolerance = float(tolerance)
        self._entity_name = str(EGO_ROLE_NAME if entity_name is None else entity_name)
        self._last = None
        self._reported = False

    @property
    def last(self) -> Optional[EcuValue]:
        """The field's value when last checked, or ``None``."""
        return self._last

    def get_details(self) -> dict[str, Any]:
        return {
            "message": self._message,
            "field": self._field,
            "value": self._value,
            "rule": self._rule.name,
            "device": self._device,
            "last": self._last,
        }

    def reset(self) -> None:
        super().reset()
        self._last = None
        self._reported = False

    def check(self, world: "carla.World", elapsed: float) -> Optional[ScenarioResult]:
        """Return a success result when the field meets the rule."""
        from ..entity.hils_entity import find_hils_entity  # noqa: PLC0415

        entity = find_hils_entity(self._entity_name)
        if entity is None:
            if not self._reported:
                self._reported = True
                logger.warning(
                    "%s: '%s' is not driven through the HILS bridge "
                    "(ego.entity=hils); there is no ECU to read",
                    self.label,
                    self._entity_name,
                )
            return None
        fields = entity.received(self._message, self._device)
        if fields is None:
            return None
        if self._field not in fields:
            if not self._reported:
                self._reported = True
                logger.warning(
                    "%s: %s has no field %r; it has %s",
                    self.label,
                    self._message,
                    self._field,
                    ", ".join(sorted(fields)),
                )
            return None
        self._last = last = fields[self._field]
        if isinstance(last, str) or isinstance(self._value, str):
            if last != self._value:
                return None
        elif not compare(float(last), self._rule, float(self._value), self._tolerance):
            return None
        return ScenarioResult(
            passed=True,
            message=(
                f"{self._message}.{self._field} is {last} "
                f"({self._rule.text} {self._value})"
            ),
            elapsed_seconds=elapsed,
        )
