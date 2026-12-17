"""Explicit nesting limits for text the framework parses (#3570).

``json.loads()``, ``ast.parse()`` and the code that walks what they build
recurse once per level of nesting.  On CPython a text nested too deep is a
``RecursionError`` (or a ``MemoryError`` from the parser), which the readers
catch; under Pyodide the C stack overflows first, and that is not an
exception: it kills the whole interpreter.  So the depth is told before the
recursive code reads the text, by scans that do not recurse, and a text past
the limit is a :class:`NestedTooDeep` -- a ``ValueError``, which every reader
of JSON already treats as "not JSON".

The YAML documents have their own limit, told from the parser's events
(:data:`~autoware_carla_scenario.authoring.persistence.MAX_YAML_NESTING`).
"""

from __future__ import annotations

import io
import json
import re
import tokenize
from typing import Any

__all__ = [
    "MAX_EXPRESSION_DEPTH",
    "MAX_JSON_NESTING",
    "NestedTooDeep",
    "check_expression_depth",
    "check_json_nesting",
    "json_nesting",
    "loads_json",
]

#: The deepest JSON the framework reads: arrays and objects inside one
#: another.  CPython's recursion limit (1000) is what bounded it before; no
#: file the framework writes nests more than a few levels.
MAX_JSON_NESTING = 1000

#: The most operators and brackets a Python expression (a ``${...}`` of a
#: scenario document, a sweep relation) may hold.  Each makes at most one
#: level of the tree ``ast.parse()`` builds and the evaluator walks, so this
#: bounds its depth without parsing it.
MAX_EXPRESSION_DEPTH = 200


class NestedTooDeep(ValueError):
    """A text nests deeper than the framework reads."""


#: A JSON string (an unterminated one runs to the end) or a bracket.
_JSON_TOKEN = re.compile(r'"(?:[^"\\]|\\.)*"?|[\[\]{}]', re.DOTALL)


def json_nesting(text: str) -> int:
    """How deep the arrays and objects of the JSON *text* nest (0 for a
    scalar), counting brackets outside strings: it does not recurse, and
    reads text that is not JSON too."""
    depth = deepest = 0
    for match in _JSON_TOKEN.finditer(text):
        token = match.group()
        if token in ("[", "{"):
            depth += 1
            deepest = max(deepest, depth)
        elif token in ("]", "}"):
            depth = max(depth - 1, 0)
    return deepest


def check_json_nesting(text: str, limit: int = MAX_JSON_NESTING) -> None:
    """Raise :class:`NestedTooDeep` when the JSON *text* nests deeper than
    *limit*."""
    if text.count("[") + text.count("{") <= limit:
        return  # cannot nest deeper: no scan
    depth = json_nesting(text)
    if depth > limit:
        raise NestedTooDeep(f"it nests {depth} levels deep, more than {limit}")


def loads_json(text: str | bytes, limit: int = MAX_JSON_NESTING) -> Any:
    """``json.loads(text)``, refusing *text* nested deeper than *limit*.

    Raises:
        NestedTooDeep: It nests too deep (a ``ValueError``).
        ValueError: It is not JSON (``json.JSONDecodeError``).
    """
    if isinstance(text, (bytes, bytearray)):
        text = bytes(text).decode("utf-8")
    check_json_nesting(text, limit)
    return json.loads(text)


#: The tokens that never add a level to an expression's tree.
_FLAT = frozenset({")", "]", "}", ",", ":"})

#: The keywords that are operators.
_KEYWORD_OPERATORS = frozenset({"and", "or", "not", "if", "else", "in", "is", "lambda"})


def check_expression_depth(source: str, limit: int = MAX_EXPRESSION_DEPTH) -> None:
    """Raise :class:`NestedTooDeep` when the Python expression *source* holds
    more than *limit* operators and brackets.

    An upper bound on the depth of its tree, told by the tokenizer, which
    does not recurse.  A *source* the tokenizer refuses is left to
    ``ast.parse()``, which refuses it too.
    """
    count = 0
    try:
        for token in tokenize.generate_tokens(io.StringIO(source).readline):
            if token.type == tokenize.OP:
                counted = token.string not in _FLAT
            else:
                counted = (
                    token.type == tokenize.NAME and token.string in _KEYWORD_OPERATORS
                )
            if counted:
                count += 1
                if count > limit:
                    raise NestedTooDeep(
                        f"it holds more than {limit} operators and brackets"
                    )
    except (tokenize.TokenError, SyntaxError):
        return
