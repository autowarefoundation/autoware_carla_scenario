"""An enum-typed parameter as the Python API is given it (#3292).

A member's name given as text (``"LEFT"``) compared unequal to every member,
so the code fell through to its last branch: a ``TurnIndicatorAction`` turned
the indicators off, an ``AccelerationCondition`` measured the lateral
component.  :func:`enum_setting` reads a member as itself and its name, in
any case, as that member, and refuses anything else naming the parameter, as
the scenario documents' builders read a name.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, TypeVar

from .value_text import shown

__all__ = ["bool_setting", "enum_setting"]

_E = TypeVar("_E", bound=Enum)


def enum_setting(key: str, kind: type[_E], value: Any) -> _E:
    """*value* of the parameter *key* as a member of *kind*: a member, or a
    member's name in any case.

    Raises:
        ValueError: naming *key* and the members.
    """
    if isinstance(value, kind):
        return value
    if isinstance(value, str):
        wanted = value.strip().upper()
        for name, member in kind.__members__.items():
            if name.upper() == wanted:
                return member
    names = ", ".join(member.name for member in kind)
    raise ValueError(
        f"{key} must be one of {kind.__name__}'s members ({names}) or a "
        f"member's name, not {shown(value)}"
    )


def bool_setting(key: str, value: Any) -> bool:
    """*value* of the flag *key*, which must be ``True`` or ``False``:
    ``"false"`` would read as true.

    Raises:
        ValueError: naming *key*.
    """
    if not isinstance(value, bool):
        raise ValueError(f"{key} must be True or False, not {shown(value)}")
    return value
