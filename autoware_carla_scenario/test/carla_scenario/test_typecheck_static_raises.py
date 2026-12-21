"""What Python raises for that type-checks, decided from the syntax (#602, #603)."""

from __future__ import annotations

import ast
import textwrap

import pytest

from autoware_carla_scenario.typecheck.static_raises import (
    LITERAL_CHECKED,
    literal_argument_refusals,
    str_sums,
    subscripted_isinstances,
)

_IMPORTS = """\
import typing
import typing as t
import collections.abc
from typing import List, Optional, Sequence, Union
import autoware_carla_scenario as acs
from autoware_carla_scenario import (
    ElapsedTimeCondition,
    MetricCondition,
    RouteCrossingPose,
    RouteRoadsidePose,
    TimeoutCondition,
)
TYPES = (int, str)
"""


def _tree(body: str) -> ast.Module:
    return ast.parse(_IMPORTS + "def f(v, name):\n" + textwrap.indent(body, "    "))


# ---------------------------------------------------------------------------
# isinstance / issubclass with a subscripted generic (#603)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("call", "generic"),
    [
        ("isinstance(v, list[int])", "list[int]"),
        ("isinstance(v, (int, dict[str, int]))", "dict[str, int]"),
        ("isinstance(v, (int, (str, set[int])))", "set[int]"),
        ("isinstance(v, int | list[int])", "list[int]"),
        ("isinstance(v, List[int])", "List[int]"),
        ("isinstance(v, t.Sequence[int])", "t.Sequence[int]"),
        ("isinstance(v, typing.Dict[str, int])", "typing.Dict[str, int]"),
        ("isinstance(v, collections.abc.Mapping[str, int])", None),
        ("isinstance(v, Sequence[int])", "Sequence[int]"),
        ("isinstance(v, Optional[list[int]])", "list[int]"),
        ("isinstance(v, Union[int, tuple[int, int]])", "tuple[int, int]"),
        ("issubclass(v, dict[str, int])", "dict[str, int]"),
        ("issubclass(v, type[int])", "type[int]"),
    ],
)
def test_a_subscripted_generic_given_to_isinstance_is_refused(
    call: str, generic: str | None
) -> None:
    (found,) = subscripted_isinstances(_tree(f"{call}\n"))
    assert found.line == _IMPORTS.count("\n") + 2
    assert found.column == 5
    assert "Python raises TypeError" in found.message
    function = call.split("(")[0]
    typing_alias = found.message.split("`")[1].split("[")[0] in (
        "List",
        "t.Sequence",
        "typing.Dict",
        "Sequence",
    )
    assert (
        "Subscripted generics cannot be used with class and instance checks"
        if typing_alias
        else f"{function}() argument 2 cannot be a parameterized generic"
    ) in found.message
    if generic is not None:
        assert f"`{generic}`" in found.message
    assert found.message.startswith(f"{function}() cannot take")


@pytest.mark.parametrize(
    ("generic", "typing_alias"),
    [
        ("collections.abc.Coroutine[int, int, int]", False),
        ("collections.abc.AsyncGenerator[int, None]", False),
        ("typing.AsyncGenerator[int, None]", True),
        ("typing.Coroutine[int, int, int]", True),
        ("re.Pattern[str]", False),
        ("re.Match[str]", False),
        ("typing.Pattern[str]", True),
        ("typing.Match[str]", True),
        ("typing.ContextManager[int]", True),
        ("typing.AsyncContextManager[int]", True),
        ("contextlib.AbstractContextManager[int]", False),
    ],
)
def test_the_other_generics_python_refuses_are_refused(
    generic: str, typing_alias: bool
) -> None:
    """#2513: each raises TypeError in CPython 3.10-3.14."""
    tree = ast.parse(
        "import collections.abc, contextlib, re, typing\n"
        f"def f(v):\n    return isinstance(v, {generic})\n"
    )
    (found,) = subscripted_isinstances(tree)
    assert f"`{generic}`" in found.message
    assert (
        "Subscripted generics cannot be used with class and instance checks"
        if typing_alias
        else "isinstance() argument 2 cannot be a parameterized generic"
    ) in found.message


def test_a_mapping_capture_rebinding_a_builtin_is_not_taken_for_it() -> None:
    tree = ast.parse(
        "def f(v, d):\n"
        "    match d:\n"
        "        case {**list}:\n"
        "            return isinstance(v, list[0])\n"
    )
    assert subscripted_isinstances(tree) == []


def test_the_refusal_names_the_bare_class_to_test() -> None:
    (found,) = subscripted_isinstances(_tree("isinstance(v, list[int])\n"))
    assert "test against the bare class (`list`)" in found.message
    (found,) = subscripted_isinstances(_tree("isinstance(v, typing.Literal[1])\n"))
    assert "compare the value itself" in found.message


@pytest.mark.parametrize(
    "call",
    [
        "isinstance(v, int)",
        "isinstance(v, (int, float))",
        "isinstance(v, int | float)",
        "isinstance(v, int | None)",
        "isinstance(v, List)",
        "isinstance(v, typing.Sequence)",
        "isinstance(v, Optional[int])",
        "isinstance(v, Union[int, str])",
        "isinstance(v, TYPES[0])",
        "isinstance(v, name[0])",
        "issubclass(v, dict)",
        "len(list[int].__args__)",
    ],
)
def test_classes_python_accepts_are_left_alone(call: str) -> None:
    assert subscripted_isinstances(_tree(f"{call}\n")) == []


def test_a_rebound_name_is_not_taken_for_the_builtin() -> None:
    tree = ast.parse(
        "list = {0: int}\n" "def f(v):\n" "    return isinstance(v, list[0])\n"
    )
    assert subscripted_isinstances(tree) == []
    tree = ast.parse(
        "def isinstance(a, b):\n" "    return True\n" "isinstance(1, list[int])\n"
    )
    assert subscripted_isinstances(tree) == []


# ---------------------------------------------------------------------------
# Framework classes built with literal arguments (#602)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (
            'MetricCondition("no_such_metric", label="m")',
            "MetricCondition: 'no_such_metric' is not a metric",
        ),
        ('ElapsedTimeCondition(1.0, label="")', "label must not be empty"),
        ('ElapsedTimeCondition(-1.0, label="x")', "duration_seconds must be positive"),
        (
            'RouteCrossingPose(approach="Left")',
            "RouteCrossingPose.approach must be one of ['same', 'left', "
            "'right', 'opposite', 'kerb', 'offside'], got 'Left'",
        ),
        (
            'RouteRoadsidePose(side="verge")',
            "RouteRoadsidePose.side must be one of ['left', 'right', 'kerb', "
            "'opposite'], got 'verge'",
        ),
        ('acs.RouteRoadsidePose(side="verge")', "got 'verge'"),
        ('acs.RouteLanePose(anchor="")', "RouteLanePose.anchor"),
        ("acs.RouteOppositePose(lane=0)", "RouteOppositePose.lane counts from 1"),
        # An int for a float parameter fits, as Python takes it.
        ('acs.RouteLanePose(ds=1, anchor="nowhere")', "RouteLanePose.anchor"),
        ('acs.RouteCrosswalkPose(leg="middle")', "RouteCrosswalkPose.leg"),
        ('acs.OffRoadFractionCondition(1.5, label="x")', "fraction must be in"),
        ('acs.RouteProgressCondition(tolerance=-1.0, label="x")', "tolerance"),
        ('TimeoutCondition(10.0, label="")', "label must not be empty"),
        ('acs.AlwaysTrueCondition(label="")', "label must not be empty"),
    ],
)
def test_a_literal_call_the_framework_refuses_is_refused(
    call: str, message: str
) -> None:
    (found,) = literal_argument_refusals(_tree(f"x = {call}\n"))
    assert found.line == _IMPORTS.count("\n") + 2
    assert found.column == 9
    assert "raises ValueError when the scenario runs" in found.message
    assert message in found.message, found.message


@pytest.mark.parametrize(
    "call",
    [
        'MetricCondition("offroad", label="m")',
        'ElapsedTimeCondition(1.0, label="t")',
        'RouteCrossingPose(junction=1, approach="right", turn="left")',
        'RouteRoadsidePose(ds=-3.0, side="left")',
        # Not all literals: left to the run.
        "MetricCondition(name, label='m')",
        "ElapsedTimeCondition(1.0, label=name)",
        "RouteRoadsidePose(*name)",
        "RouteRoadsidePose(**name)",
        "ElapsedTimeCondition(-1.0, acs.ComparisonRule.LESS_THAN, label='x')",
        # A type error is ty's to report, not this pass's.
        "ElapsedTimeCondition('soon', label='x')",
        "ElapsedTimeCondition(1.0, 2.0, 3.0, 4.0, label='x')",
        # A value of the wrong type raises ValueError in the constructor, but
        # ty reports the mismatch better.
        "acs.RouteProgressCondition('near', label='x')",
        "acs.RouteLanePose(anchor=3)",
        "RouteRoadsidePose(side=1)",
    ],
)
def test_a_call_the_framework_accepts_or_cannot_be_decided_passes(call: str) -> None:
    assert literal_argument_refusals(_tree(f"x = {call}\n")) == []


def test_a_class_not_listed_or_not_the_frameworks_is_not_built() -> None:
    tree = ast.parse(
        "from autoware_carla_scenario import SpeedCondition\n"
        "class RouteRoadsidePose:\n"
        "    def __init__(self, side: str) -> None:\n"
        "        pass\n"
        "RouteRoadsidePose(side='verge')\n"
        "SpeedCondition(label='')\n"
    )
    assert literal_argument_refusals(tree) == []


def test_a_name_two_imports_bind_is_not_resolved() -> None:
    # Either order of a try/except ImportError fallback: the name is neither.
    for first, second in (
        ("autoware_carla_scenario", "mylib"),
        ("mylib", "autoware_carla_scenario"),
    ):
        tree = ast.parse(
            "try:\n"
            f"    from {first} import RouteRoadsidePose\n"
            "except ImportError:\n"
            f"    from {second} import RouteRoadsidePose\n"
            "RouteRoadsidePose(side='verge')\n"
        )
        assert literal_argument_refusals(tree) == []
    # Nor is a builtin name an import binds twice taken for the builtin.
    tree = ast.parse(
        "from a import list\nfrom b import list\nisinstance(1, list[int])\n"
    )
    assert subscripted_isinstances(tree) == []


def test_a_framework_call_not_listed_imports_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autoware_carla_scenario.typecheck import static_raises

    def refuse(*_: object) -> None:
        raise AssertionError("imported a framework module")

    monkeypatch.setattr(static_raises, "_resolve", refuse)
    monkeypatch.setattr(static_raises, "_checked_classes", refuse)
    tree = ast.parse(
        "import autoware_carla_scenario as acs\n"
        "from autoware_carla_scenario.ros2.bridge import Bridge\n"
        "Bridge('x')\n"
        "acs.ScenarioRunner('x')\n"
        "acs.autoware_bridge.Something(1)\n"
    )
    assert literal_argument_refusals(tree) == []


def test_a_class_that_imports_carla_is_checked_too() -> None:
    """typesafe_carla 1.0 builds nothing on import, so a condition (which
    imports typesafe_carla.carla) is built with its literals like a pose."""
    tree = ast.parse(
        "from autoware_carla_scenario import MetricCondition, RouteRoadsidePose\n"
        "MetricCondition('nope', label='m')\n"
        "RouteRoadsidePose(side='verge')\n"
    )
    assert [f.line for f in literal_argument_refusals(tree)] == [2, 3]


def test_every_listed_class_is_importable() -> None:
    import importlib

    for dotted in LITERAL_CHECKED:
        module, name = dotted.rsplit(".", 1)
        assert isinstance(getattr(importlib.import_module(module), name), type)


# ---------------------------------------------------------------------------
# sum() of strings (#625)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("call", "says"),
    [
        ('sum(["a", "b"], "")', "sum() can't sum strings [use ''.join(seq) instead]"),
        ('sum(v, start="-")', "sum() can't sum strings"),
        ('sum(v, f"{name}")', "sum() can't sum strings"),
        ("sum(v, str())", "sum() can't sum strings"),
        ('sum(v, b"")', "sum() can't sum bytes [use b''.join(seq) instead]"),
        ("sum(v, bytearray())", "sum() can't sum bytearray"),
    ],
)
def test_sum_with_a_str_start_is_refused(call: str, says: str) -> None:
    # Python's own rule: TypeError before anything is added (#625).
    (found,) = str_sums(_tree(f"x = {call}\n"))
    assert says in found.message
    assert "TypeError" in found.message
    assert found.line == _IMPORTS.count("\n") + 2


@pytest.mark.parametrize(
    "call",
    ["sum(v)", "sum(v, 0)", "sum(v, 0.0)", "sum(v, [])", "sum(v, name)", "sum(*v)"],
)
def test_sum_of_numbers_or_an_unknown_start_is_left_alone(call: str) -> None:
    assert str_sums(_tree(f"x = {call}\n")) == []


def test_a_rebound_sum_is_left_alone() -> None:
    tree = ast.parse('def sum(a, b):\n    return a\nsum([1], "")\n')
    assert str_sums(tree) == []
