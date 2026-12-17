"""The explicit nesting limits (#3570): told without recursing, so that a text
nested too deep is refused before the code that would overflow Pyodide's
stack reads it."""

from __future__ import annotations

import json
import sys

import pytest

from autoware_carla_scenario.authoring.parameters import (
    ExpressionError,
    parse_expression,
)
from autoware_carla_scenario.nesting import (
    MAX_EXPRESSION_DEPTH,
    MAX_JSON_NESTING,
    NestedTooDeep,
    check_expression_depth,
    check_json_nesting,
    json_nesting,
    loads_json,
)
from autoware_carla_scenario.sweeper.relations import parse_relation, parse_term


@pytest.mark.parametrize(
    ("text", "depth"),
    [
        ("1", 0),
        ("[]", 1),
        ('{"a": [1, {"b": []}]}', 4),
        ('["[[[[", "]]"]', 1),  # brackets in strings do not count
        ('["\\"[[["]', 1),  # nor after an escaped quote
        ('["[[[', 1),  # an unterminated string runs to the end
        ("]]][[", 2),  # not JSON: read all the same
    ],
)
def test_json_nesting(text: str, depth: int) -> None:
    assert json_nesting(text) == depth


def test_json_at_the_limit_is_read() -> None:
    text = "[" * MAX_JSON_NESTING + "]" * MAX_JSON_NESTING
    check_json_nesting(text)
    limit = sys.getrecursionlimit()
    sys.setrecursionlimit(max(limit, MAX_JSON_NESTING + 500))
    try:
        assert loads_json(text) == json.loads(text)
    finally:
        sys.setrecursionlimit(limit)


def test_json_past_the_limit_is_refused_without_parsing() -> None:
    text = "[" * 100_000 + "]" * 100_000
    with pytest.raises(NestedTooDeep, match="100000 levels deep, more than 1000"):
        loads_json(text)
    assert issubclass(NestedTooDeep, ValueError)


def test_loads_json_reads_bytes_and_refuses_what_json_refuses() -> None:
    assert loads_json(b'{"a": 1}') == {"a": 1}
    with pytest.raises(json.JSONDecodeError):
        loads_json("{")


def test_a_wide_json_is_not_deep() -> None:
    text = json.dumps([{"a": [1]} for _ in range(5 * MAX_JSON_NESTING)])
    assert loads_json(text)[0] == {"a": [1]}


def test_an_expression_at_the_limit_is_read() -> None:
    source = "1" + " + 1" * MAX_EXPRESSION_DEPTH
    check_expression_depth(source)
    assert parse_expression(source).text == source


@pytest.mark.parametrize(
    "source",
    [
        "1" + " + 1" * (MAX_EXPRESSION_DEPTH + 1),
        "not " * (MAX_EXPRESSION_DEPTH + 1) + "x",
        "-" * 100_000 + "1",
    ],
    ids=["sum", "not", "unary-minus"],
)
def test_an_expression_past_the_limit_is_refused(source: str) -> None:
    with pytest.raises(NestedTooDeep):
        check_expression_depth(source)
    with pytest.raises(ExpressionError, match="nested too deep"):
        parse_expression(source)


def test_an_expression_the_tokenizer_refuses_is_left_to_the_parser() -> None:
    check_expression_depth("(" * 10)  # unclosed: ast.parse() refuses it
    deep = "(" * 201 + "1" + ")" * 201
    if sys.version_info >= (3, 12):
        # The C tokenizer (3.12 on) refuses more than 200 nested brackets
        # itself, so the count never reaches them: the parser refuses them.
        check_expression_depth(deep)
        with pytest.raises(ExpressionError, match="does not parse"):
            parse_expression(deep)
    else:
        # The pure-Python tokenizer before 3.12 has no such limit: the
        # count refuses them.
        with pytest.raises(NestedTooDeep):
            check_expression_depth(deep)
        with pytest.raises(ExpressionError, match="nested too deep"):
            parse_expression(deep)


def test_a_relation_or_term_past_the_limit_is_refused() -> None:
    deep = "a.x" + " + 1" * (MAX_EXPRESSION_DEPTH + 1)
    with pytest.raises(ValueError, match="nested too deep"):
        parse_relation(deep + " > 0", "sweep.relations[0]")
    with pytest.raises(ValueError, match="nested too deep"):
        parse_term(deep, "sweep.term")
