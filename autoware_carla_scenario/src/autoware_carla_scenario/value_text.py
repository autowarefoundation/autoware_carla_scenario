"""A config value as an error message shows it, a huge integer included.

Python's integers have no size limit, so a Hydra override or an unquoted YAML
integer can hand a config validator ``10**400``: ``float()`` and
``math.isfinite()`` raise ``OverflowError`` on it, and ``repr()`` raises
``ValueError`` on one of more digits than ``sys.get_int_max_str_digits()``.
A validator that refuses such a value with its keyed ``ValueError`` shows it
through :func:`shown`, which never raises (#1652); one that knows it holds
such an integer shows it through :func:`huge_integer` (``hils.config`` does).

And a text as a page shows it (:func:`display_text`): a file name that is not
UTF-8, with its lone surrogates replaced, which both web applications, the
viewer and the editor, show through it (#2767), neither importing the other.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

__all__ = ["display_text", "huge_integer", "shown"]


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
    if TYPE_CHECKING:
        # Codon's int has no bit_length(): the check counts the bits.  Python
        # never runs this (a loop a bit at a time is quadratic in the size of
        # Python's integers).
        bits = 0
        while magnitude:
            magnitude >>= 1
            bits += 1
    else:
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
