"""How a sweep's grid writes a case: a number in an override, the key a
case's tags are written to, and what a tag's name looks like.

Kept apart from :mod:`.grid` (which holds a sweep's sections as mappings of
mixed value types and imports :mod:`.relations` and Hydra's override parser)
so the library check compiles it (docs/typecheck.md); :mod:`.grid`
re-exports it.
"""

from __future__ import annotations

import math
import re

__all__ = [
    "CASE_TAGS_KEY",
    "TAG_PATTERN",
    "number_text",
]

#: The key a case's tags are written to.
CASE_TAGS_KEY = "scenario.case_tags"
#: What a tag's name must look like: a Hydra list element as written.
TAG_PATTERN = re.compile(r"^[a-z0-9_]+$")


def _is_whole(value: float) -> bool:
    """``value.is_integer()``, which Codon's float lacks: a finite value with
    no fractional part."""
    return math.isfinite(value) and math.floor(value) == value


def number_text(value: float) -> str:
    """*value* as an override writes it: a whole number without a decimal
    point; else rounded to 1e-9, as a drawn value is."""
    rounded = round(float(value), 9)
    if _is_whole(rounded):
        return str(int(rounded))
    return repr(rounded)
