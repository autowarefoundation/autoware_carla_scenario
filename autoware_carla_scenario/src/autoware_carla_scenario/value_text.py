"""A config value as an error message shows it, a huge integer included.

Python's integers have no size limit, so a Hydra override or an unquoted YAML
integer can hand a config validator ``10**400``: ``float()`` and
``math.isfinite()`` raise ``OverflowError`` on it, and ``repr()`` raises
``ValueError`` on one of more digits than ``sys.get_int_max_str_digits()``.
A validator that refuses such a value with its keyed ``ValueError`` shows it
through :func:`shown`, which never raises (#1652); one that knows it holds
such an integer shows it through :func:`huge_integer` (``hils.config`` does).

And a text as it is shown (:func:`display_text`): a file name that is not
UTF-8, with its lone surrogates replaced (#2767); and a text as a stream can
write it (:func:`printable_text`), such a name as a backslash escape (#2956),
which :func:`print_printable` prints to stdout (#3913).
"""

from __future__ import annotations

import sys
from typing import Any, TextIO

__all__ = [
    "display_text",
    "huge_integer",
    "print_printable",
    "printable_text",
    "shown",
]


def shown(value: Any) -> str:
    """``repr(value)`` for an error message, or, for an integer too long for
    ``repr()`` or a value holding one, a description of it
    (``an integer of about 10**5000``), or for a value nested too deep for
    ``repr()`` (YAML aliases nest a list without nesting the document)."""
    try:
        return repr(value)
    except ValueError:
        if isinstance(value, int):
            return huge_integer(value)
        return f"a {type(value).__name__} holding an integer too long to show"
    except RecursionError:
        return f"a {type(value).__name__} nested too deep to show"


def huge_integer(value: int) -> str:
    """How an error message shows an integer too long for ``repr()``, which
    refuses one of more digits than ``sys.get_int_max_str_digits()``:
    ``an integer of about 10**5000`` (or ``-10**5000``), its number of
    decimal digits worked out from its number of bits."""
    sign = "-" if value < 0 else ""
    magnitude = abs(value)
    bits = magnitude.bit_length()
    return f"an integer of about {sign}10**{int(bits * 0.30103)}"


def display_text(text: str) -> str:
    """*text* with each lone surrogate replaced by U+FFFD, to be shown.

    A file name that is not UTF-8 reads as a stem holding surrogate escapes
    (``os.fsdecode``), and ``json.loads`` reads ``"\\udce9"`` as a lone
    surrogate (what ``json.dumps`` writes of such a name); neither can be
    encoded as UTF-8, so a page showing one failed (#2767). Only what is
    shown is replaced: a stem a path is built with stays as it was read, so
    that the path still names the file."""
    if text.isascii():
        return text
    return "".join(["\ufffd" if 0xD800 <= ord(c) <= 0xDFFF else c for c in text])


def printable_text(text: str, stream: TextIO) -> str:
    """*text* as *stream* can write it: what its encoding has no bytes for (a
    lone surrogate of a file name that is not UTF-8, #2956) as a backslash
    escape, as stderr writes it, rather than a UnicodeEncodeError.  A stream
    that writes a surrogate back as the byte it came from (surrogateescape:
    the C locale, UTF-8 mode) is left to, so a file name prints as it is."""
    if getattr(stream, "errors", None) == "surrogateescape":
        return text
    encoding = getattr(stream, "encoding", None) or "utf-8"
    try:
        return text.encode(encoding, "backslashreplace").decode(encoding)
    except LookupError:
        return text


def print_printable(text: str) -> None:
    """Print *text* to stdout as it can write it (:func:`printable_text`):
    a batch's summary table and the SLURM hints name cases whose text can
    hold a lone surrogate, which a strict stdout would refuse part way
    through (#3913).  ``sys.stdout`` is read at each call."""
    print(printable_text(text, sys.stdout))  # noqa: T201
