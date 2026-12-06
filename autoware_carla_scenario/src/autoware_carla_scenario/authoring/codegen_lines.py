"""Whether the builder generator's rendered lines fit the formatter's width.

:mod:`.codegen` renders the source ``ruff-format`` would write rather than
predicting how it wraps, which holds only while every line it renders fits
within the formatter's line width.  The checks of that -- a builder's
``kwarg=expression,`` lines and the one-line ``raise`` of a discriminated
argument -- and the error the generator raises live here, free of the runtime
introspection and the templates, so that the library check compiles them;
:mod:`.codegen` re-exports them.
"""

from __future__ import annotations

__all__ = ["LINE_LENGTH", "GenerationError", "check_arguments_fit", "raise_line"]


class GenerationError(Exception):
    """Raised when a spec and the constructor it targets disagree."""


#: Line width ``ruff-format`` wraps at.  The generator has to render what the
#: formatter would write, or the committed file and the drift check disagree
#: forever: regenerating produces a line the formatter then rewraps, and the
#: check fails again on the same spec with no way to satisfy it.
LINE_LENGTH = 88


def check_arguments_fit(args: list[tuple[str, str]], where: str) -> None:
    """Fail when a rendered ``kwarg=expression,`` line is wider than the formatter.

    The generator renders what ``ruff-format`` would write rather than
    predicting how it wraps, which holds only while each line fits.  One that
    does not is rewrapped by the formatter the moment it is committed, and the
    drift check then compares the wrapped file against freshly generated
    unwrapped source and fails on every run with nothing to change.

    Reported here, at generation time, because the failure is otherwise a
    staleness error that regenerating does not fix -- which says nothing about
    the field whose name got long enough to cause it.
    """
    for name, expression in args:
        line = f"{' ' * 8}{name}={expression},"
        if len(line) > LINE_LENGTH:
            raise GenerationError(
                f"{where}: the argument for {name!r} renders {len(line)} "
                f"characters wide and the formatter wraps at {LINE_LENGTH}, "
                f"which the drift check cannot survive. Shorten the field name "
                f"with an argmap entry, or the enum's."
            )


def raise_line(type_id: str, discriminator: str, where: str) -> str:
    """Render the unreachable ``else`` of a discriminated argument, on one line.

    It has to be one line because that is what ``ruff-format`` leaves a short
    single-argument call as.  A message long enough to be wrapped would be
    rendered one way here and stored another way on disk, so the length is
    checked rather than hoped for.
    """
    line = (
        f'raise ValueError(f"{type_id}: unknown {discriminator} '
        f"{{params['{discriminator}']!r}}\")"
    )
    if len(line) + 8 > LINE_LENGTH:
        raise GenerationError(
            f"{where}: the error message for {discriminator!r} does not fit on "
            f"one line, which the drift check needs. Shorten the type id or the "
            f"field name."
        )
    return line
