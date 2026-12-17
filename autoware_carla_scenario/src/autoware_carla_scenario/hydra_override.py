"""Quote a string as the value of a Hydra command-line override."""

from __future__ import annotations

import re

__all__ = ["quote_value", "quote_value_always"]

#: A value Hydra reads back unquoted as this very string, unless it is one of
#: :data:`_NOT_A_STRING`'s tokens.
_SIMPLE = re.compile(r"^[A-Za-z0-9_.:/@+-]+$")

#: An unquoted value Hydra reads as something other than that string: its
#: grammar's INT, FLOAT, BOOL and NULL tokens (``hydra/grammar/OverrideLexer.g4``).
_NOT_A_STRING = re.compile(
    r"[+-]?(?:"
    r"(?:0|[1-9](?:_?\d)*)"  # INT
    r"|(?:(?:0|[1-9](?:_?\d)*)\.|(?:0|[1-9](?:_?\d)*)?\.\d(?:_?\d)*)"  # POINT_FLOAT
    r"(?:[eE][+-]?\d(?:_?\d)*)?"
    r"|(?:0|[1-9](?:_?\d)*)[eE][+-]?\d(?:_?\d)*"  # EXPONENT_FLOAT
    r"|inf|nan"
    r")|true|false|null",
    re.IGNORECASE,
)
#: A run of backslashes a quote ends.
_BEFORE_QUOTE = re.compile(r"(\\*)'")


def quote_value(value: str) -> str:
    """*value* as a Hydra override's value that Hydra reads back as exactly
    this string: as it is when plain, else single-quoted.

    In a quoted value Hydra un-escapes only what the grammar's
    ``QUOTED_VALUE`` needs (``_unescape_quoted_string``): a quote is ``\\'``,
    and a run of backslashes is doubled when a quote or the end of the value
    follows it; every other backslash is itself (``a\\b`` is ``a\\b``).
    """
    if _SIMPLE.fullmatch(value) and not _NOT_A_STRING.fullmatch(value):
        return value
    return quote_value_always(value)


def quote_value_always(value: str) -> str:
    """*value* single-quoted, as :func:`quote_value` quotes it."""
    body = _BEFORE_QUOTE.sub(lambda m: m[1] * 2 + "\\'", value)
    # The run of backslashes that ends the value, doubled: what
    # `re.sub(r"(\\+)\Z", ...)` would.
    trailing = len(body) - len(body.rstrip("\\"))
    return "'" + body + "\\" * trailing + "'"
