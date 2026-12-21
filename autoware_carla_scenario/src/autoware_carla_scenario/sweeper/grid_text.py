"""How a sweep's grid writes a case: a number in an override, the key a
case's tags are written to, and what a tag's name looks like.

Kept apart from :mod:`.grid` (which holds a sweep's sections as mappings of
mixed value types and imports :mod:`.relations` and Hydra's override parser);
:mod:`.grid` re-exports it.
"""

from __future__ import annotations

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


def number_text(value: float) -> str:
    """*value* as an override writes it: a whole number without a decimal
    point; else rounded to 1e-9, as a drawn value is.  A ``type: values``
    list holds only values rounding keeps (:mod:`.distributions`, #3658), so
    each case writes one of them."""
    rounded = round(float(value), 9)
    if float(rounded).is_integer():
        return str(int(rounded))
    return repr(rounded)
