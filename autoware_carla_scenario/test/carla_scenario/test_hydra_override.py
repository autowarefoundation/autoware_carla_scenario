"""quote_value: a string as a Hydra override value Hydra reads back unchanged."""

from __future__ import annotations

import pytest
from hydra.core.override_parser.overrides_parser import OverridesParser

from autoware_carla_scenario.hydra_override import quote_value, quote_value_always

VALUES = [
    "plain",
    "a/b.yaml",
    "with space",
    "1",
    "1.5",
    "-3e4",
    "true",
    "NULL",
    "nan",
    "it's",
    "a\\b",
    "end\\",
    "\\'",
    "a,b",
    "${x}",
    "",
    "[1, 2]",
]


def _parsed(value: str) -> object:
    override = OverridesParser.create().parse_override(f"key={value}")
    return override.value()


@pytest.mark.parametrize("value", VALUES)
def test_hydra_reads_the_quoted_value_back(value: str) -> None:
    assert _parsed(quote_value(value)) == value


@pytest.mark.parametrize("value", VALUES)
def test_hydra_reads_the_always_quoted_value_back(value: str) -> None:
    assert _parsed(quote_value_always(value)) == value


def test_a_plain_value_stays_bare() -> None:
    assert quote_value("conf/map.yaml") == "conf/map.yaml"


@pytest.mark.parametrize("value", ["1", "2.0", "true", "null", "inf"])
def test_a_value_hydra_reads_as_no_string_is_quoted(value: str) -> None:
    assert quote_value(value) == f"'{value}'"
