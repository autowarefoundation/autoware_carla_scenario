"""What YAML 1.1 makes of a plain scalar that does not mean what it looks like.

The parser-free half of :mod:`.config`'s refusal of unquoted YAML 1.1 forms:
given the tag a plain scalar resolved to and its text, whether it is one of
the forms YAML 1.2 reads differently -- octal ``0102``, sexagesimal ``1:30``,
``yes``/``no``/``on``/``off`` -- and, if so, what YAML 1.1 reads and how to
write it instead.  Nothing here imports yaml or walks a document;
:mod:`.config` uses it and re-exports it.
"""

from __future__ import annotations

import re
from typing import Optional

__all__ = [
    "YAML_BOOL",
    "YAML_FLOAT",
    "YAML_INT",
    "YAML_STR",
    "yaml11_reading",
]

#: The tags YAML's resolver gives a plain scalar read as an integer, a float
#: or a boolean.
YAML_INT = "tag:yaml.org,2002:int"
YAML_FLOAT = "tag:yaml.org,2002:float"
YAML_BOOL = "tag:yaml.org,2002:bool"
YAML_STR = "tag:yaml.org,2002:str"

#: A YAML 1.2 float with an exponent.  YAML 1.1 reads one as a number only
#: with a dot and a signed exponent (``1.0e-3``), so ``1e-3``, ``2e1`` and
#: ``1.0e3`` resolve to text there.
_EXPONENT = re.compile(r"[-+]?(?:\.[0-9]+|[0-9]+(?:\.[0-9]*)?)[eE][-+]?[0-9]+")


def yaml11_reading(tag: str, text: str) -> Optional[str]:
    """What YAML 1.1 makes of the plain scalar *text* (resolved to *tag*) when
    that is not what it looks like, and how to write it instead; else None.

    These are the forms YAML 1.2 reads differently: ``0102`` (octal 66),
    ``1:30`` (sexagesimal 90), ``yes``/``no``/``on``/``off`` (booleans) and
    an exponent without a dot or a sign, ``1e-3`` (text, #3263).
    ``0x7DF``, ``1_000``, ``1.5``, ``1.0e-3`` and ``true`` mean what they say.
    """
    if tag == YAML_STR and _EXPONENT.fullmatch(text):
        mantissa, exponent = re.split("[eE]", text)
        if "." not in mantissa:
            mantissa += ".0"
        elif mantissa[:1] in "+-" and mantissa[1:2] == ".":
            # YAML 1.1 takes a leading dot unsigned only: -0.5e+3.
            mantissa = mantissa[0] + "0" + mantissa[1:]
        if exponent[0] not in "+-":
            exponent = "+" + exponent
        return f"text, not a number; write {mantissa}e{exponent}"
    digits = text.lstrip("+-").replace("_", "")
    if tag == YAML_BOOL and text.lower() in ("yes", "no", "on", "off"):
        truth = text.lower() in ("yes", "on")
        return f"the boolean {truth}; write {str(truth).lower()}"
    if tag in (YAML_INT, YAML_FLOAT) and ":" in digits:
        return "a sexagesimal (base 60) number; write it in decimal"
    if (
        tag == YAML_INT
        and len(digits) > 1
        and digits[0] == "0"
        and digits[1] in "01234567"
    ):
        value = int(digits, 8) * (-1 if text.startswith("-") else 1)
        return f"the octal number {value}; write {value} or {value:#x}"
    return None
