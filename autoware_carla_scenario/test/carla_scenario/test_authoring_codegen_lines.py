"""Tests for authoring.codegen_lines: whether the generator's lines fit.

The module was split out of authoring.codegen so that the library check
compiles it; ``_OldLines`` below is a frozen copy of the code as it stood in
codegen, and the seeded check holds the module to it.
"""

from __future__ import annotations

import random
import string
from collections.abc import Callable
from typing import Any

import pytest

from autoware_carla_scenario.authoring import codegen, codegen_lines
from autoware_carla_scenario.authoring.codegen_lines import (
    LINE_LENGTH,
    GenerationError,
    check_arguments_fit,
    raise_line,
)


class _OldLines:
    """authoring.codegen's line checks before the split, verbatim."""

    class GenerationError(Exception):
        pass

    LINE_LENGTH = 88

    @classmethod
    def check_arguments_fit(cls, args: Any, where: Any) -> None:
        for name, expression in args:
            line = f"{' ' * 8}{name}={expression},"
            if len(line) > cls.LINE_LENGTH:
                raise cls.GenerationError(
                    f"{where}: the argument for {name!r} renders {len(line)} "
                    f"characters wide and the formatter wraps at {cls.LINE_LENGTH}, "
                    f"which the drift check cannot survive. Shorten the field name "
                    f"with an argmap entry, or the enum's."
                )

    @classmethod
    def raise_line(cls, type_id: Any, discriminator: Any, where: Any) -> str:
        line = (
            f'raise ValueError(f"{type_id}: unknown {discriminator} '
            f"{{params['{discriminator}']!r}}\")"
        )
        if len(line) + 8 > cls.LINE_LENGTH:
            raise cls.GenerationError(
                f"{where}: the error message for {discriminator!r} does not fit on "
                f"one line, which the drift check needs. Shorten the type id or the "
                f"field name."
            )
        return line


def test_codegen_re_exports_the_same_objects() -> None:
    assert codegen.GenerationError is GenerationError
    assert codegen.LINE_LENGTH == LINE_LENGTH == 88
    assert codegen._check_arguments_fit is check_arguments_fit
    assert codegen._raise_line is raise_line
    assert "GenerationError" in codegen.__all__


def test_an_argument_fits_up_to_the_line_length() -> None:
    # 8 spaces, the name, "=", the expression and "," make 88 characters.
    check_arguments_fit([("a" * 78, "")], "here")
    with pytest.raises(GenerationError, match="renders 89 characters wide"):
        check_arguments_fit([("a" * 79, "")], "here")


def test_the_first_argument_too_wide_is_reported() -> None:
    with pytest.raises(GenerationError) as raised:
        check_arguments_fit([("ok", "x"), ("long", "y" * 90), ("later", "z" * 99)], "w")
    assert str(raised.value).startswith("w: the argument for 'long' renders 104 ")


def test_raise_line_renders_one_line() -> None:
    assert raise_line("lane_change", "mode", "w") == (
        "raise ValueError(f\"lane_change: unknown mode {params['mode']!r}\")"
    )


def test_raise_line_refuses_a_line_too_long() -> None:
    with pytest.raises(GenerationError, match="for 'kind' does not fit"):
        raise_line("t" * 60, "kind", "w")


def test_a_non_ascii_name_counts_characters() -> None:
    name = chr(0xE9) * 78  # e with an acute accent
    check_arguments_fit([(name, "")], "w")
    with pytest.raises(GenerationError):
        check_arguments_fit([(name + chr(0x4E2D), "")], "w")


def _outcome(call: Callable[[], Any]) -> tuple[Any, ...]:
    try:
        return ("ok", call())
    except _OldLines.GenerationError as exc:
        return ("GenerationError", str(exc))
    except codegen_lines.GenerationError as exc:
        return ("GenerationError", str(exc))
    except Exception as exc:  # noqa: BLE001 - compared by type and message
        return (type(exc).__name__, str(exc))


def test_matches_the_code_it_was_moved_from() -> None:
    rng = random.Random(2026)
    alphabet = string.printable + chr(0xE9) + chr(0x4E2D) + chr(0x1F600) + "'\"{}\\"

    def text() -> str:
        size = max(0, rng.choice([0, 1, 5, 20, 40, 70, 80, 90]) + rng.randint(-3, 3))
        return "".join(rng.choice(alphabet) for _ in range(size))

    for _ in range(3000):
        type_id, discriminator, where = text(), text(), text()
        assert _outcome(lambda: raise_line(type_id, discriminator, where)) == _outcome(
            lambda: _OldLines.raise_line(type_id, discriminator, where)
        )
        args = [(text(), text()) for _ in range(rng.randint(0, 4))]
        assert _outcome(lambda: check_arguments_fit(args, where)) == _outcome(
            lambda: _OldLines.check_arguments_fit(args, where)
        )
