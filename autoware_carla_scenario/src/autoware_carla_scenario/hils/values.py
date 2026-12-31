"""The values of an ECU's fields as a scenario writes them.

Free of hilspy and of CARLA: the actions, the conditions and the scenario
editor's checks read it.
"""

from __future__ import annotations

import math
from typing import Dict, List, Mapping, Tuple, Union

__all__ = ["EcuValue", "ecu_fields", "ecu_value"]

#: A field's value: a number, a boolean, or text (a state, an enumeration's
#: item, a value table's label).
EcuValue = Union[bool, int, float, str]


def ecu_value(value: object, where: str) -> EcuValue:
    """*value*, text read as an editor's text field is: ``true``, ``false``
    and numbers as such, anything else as the text.

    Raises:
        ValueError: *value* is none of :data:`EcuValue`, or is not finite.
    """
    if isinstance(value, str):
        text = value.strip()
        if text in ("true", "false"):
            return text == "true"
        for kind in (int, float):
            try:
                value = kind(text)
                break
            except ValueError:
                continue
        else:
            return text
    if not isinstance(value, (bool, int, float)):
        raise ValueError(
            f"{where}: expected a number, a boolean or text, got {value!r}"
        )
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{where}: expected a finite number, got {value!r}")
    return value


def ecu_fields(
    fields: Union[Mapping[str, EcuValue], str], where: str
) -> Dict[str, EcuValue]:
    """*fields*, or the ``name=value, ...`` text, by name.

    Raises:
        ValueError: There is none, one has no name or no value, or one is
            given twice.
    """
    if isinstance(fields, str):
        pairs: List[Tuple[object, object]] = []
        for part in fields.split(","):
            if not part.strip():
                continue
            name, equals, text = part.partition("=")
            if not equals or not text.strip():
                raise ValueError(f"{where}: expected name=value, got {part.strip()!r}")
            pairs.append((name, text))
    else:
        pairs = list(fields.items())
    result: Dict[str, EcuValue] = {}
    for label, value in pairs:
        key = str(label).strip()
        if not key:
            raise ValueError(f"{where}: a field has no name")
        if key in result:
            raise ValueError(f"{where}: {key} is given twice")
        result[key] = ecu_value(value, f"{where}: {key}")
    if not result:
        raise ValueError(f"{where}: names no field")
    return result
