"""Quote a string as the value of a Hydra command-line override."""

from __future__ import annotations

import re
from pathlib import Path

__all__ = [
    "OutputDirRefused",
    "quote_output_dir",
    "quote_value",
    "quote_value_always",
    "refuse_interpolation",
]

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
#: A run of backslashes an OmegaConf interpolation's ``${`` ends.
_BEFORE_INTERPOLATION = re.compile(r"(\\*)\$\{")


def quote_value(value: str) -> str:
    """*value* as a Hydra override's value that the config Hydra composes
    holds as exactly this string: as it is when plain, else single-quoted.

    In a quoted value Hydra un-escapes only what the grammar's
    ``QUOTED_VALUE`` needs (``_unescape_quoted_string``): a quote is ``\\'``,
    and a run of backslashes is doubled when a quote or the end of the value
    follows it; every other backslash is itself (``a\\b`` is ``a\\b``).

    OmegaConf then reads the string Hydra gives as a config value, and
    resolves each ``${`` in it as an interpolation, quoted or not (#3665):
    so a ``${`` is written ``\\${``, and a run of backslashes before it is
    doubled (OmegaConf's ``\\\\${`` is a backslash and an interpolation).
    Every other backslash or ``$`` is itself to OmegaConf too.
    """
    if _SIMPLE.fullmatch(value) and not _NOT_A_STRING.fullmatch(value):
        return value
    return quote_value_always(value)


def quote_value_always(value: str) -> str:
    """*value* single-quoted, as :func:`quote_value` quotes it."""
    # OmegaConf's escapes first, then Hydra's: the backslashes the first adds
    # come before a `$`, which the second leaves as they are.
    body = _BEFORE_INTERPOLATION.sub(lambda m: m[1] * 2 + "\\${", value)
    body = _BEFORE_QUOTE.sub(lambda m: m[1] * 2 + "\\'", body)
    # The run of backslashes that ends the value, doubled: what
    # `re.sub(r"(\\+)\Z", ...)` would.
    trailing = len(body) - len(body.rstrip("\\"))
    return "'" + body + "\\" * trailing + "'"


class OutputDirRefused(ValueError):
    """An output directory Hydra cannot run in: its path holds a ``${``."""


def refuse_interpolation(directory: Path | str, what: str) -> None:
    """Refuse *directory*, named *what* in the message, when it holds a
    ``${``: as ``hydra.run.dir`` or ``hydra.sweep.dir``, no quoting keeps it.

    :func:`quote_value` escapes the ``${`` so that the config holds the
    directory as it is, but Hydra then assigns that resolved directory to
    ``hydra.runtime.output_dir``, where OmegaConf reads the ``${`` as an
    interpolation again (#3665): the run writes elsewhere, or fails.

    Raises:
        OutputDirRefused: *directory* holds a ``${``.
    """
    text = str(directory)
    if "${" in text:
        raise OutputDirRefused(
            f"{what} {text!r} holds '${{', which Hydra reads as an OmegaConf "
            "interpolation in its output directory whatever the quoting; "
            "choose a directory without one"
        )


def quote_output_dir(directory: Path | str, what: str) -> str:
    """*directory* as the value of a ``hydra.run.dir=`` or
    ``hydra.sweep.dir=`` override (:func:`quote_value`), once
    :func:`refuse_interpolation` has checked it.

    Raises:
        OutputDirRefused: *directory* holds a ``${``.
    """
    refuse_interpolation(directory, what)
    return quote_value(str(directory))
