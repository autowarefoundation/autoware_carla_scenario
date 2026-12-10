"""usage.md's table of the shipped ``intersection_passing`` configs reads as
the configs do (#3220): it said 15 s and 10 s where the configs time out at
25 s."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

_PACKAGE_ROOT = Path(__file__).resolve().parents[2]
_USAGE = _PACKAGE_ROOT / "docs" / "usage.md"
_CONFIGS = (
    _PACKAGE_ROOT
    / "src"
    / "autoware_carla_scenario"
    / "examples"
    / "conf"
    / "scenario"
    / "intersection_passing"
)
_ROW = re.compile(
    r"^\| `intersection_passing/(?P<name>\w+)` \| `(?P<turn>\w+)` "
    r"\| `(?P<timeout>[\d.]+)` \| `(?P<min_speed>[\w.]+)` \|"
)


def _rows() -> dict[str, dict[str, str]]:
    return {
        match["name"]: match.groupdict()
        for line in _USAGE.read_text(encoding="utf-8").splitlines()
        if (match := _ROW.match(line))
    }


def _shown(value: Any) -> str:
    return "null" if value is None else str(value)


def test_the_table_lists_every_shipped_config() -> None:
    assert sorted(_rows()) == sorted(path.stem for path in _CONFIGS.glob("*.yaml"))


@pytest.mark.parametrize("name", sorted(path.stem for path in _CONFIGS.glob("*.yaml")))
def test_each_row_reads_as_its_config(name: str) -> None:
    row = _rows()[name]
    scenario = yaml.safe_load((_CONFIGS / f"{name}.yaml").read_text(encoding="utf-8"))[
        "scenario"
    ]
    assert row["turn"] == _shown(scenario.get("turn_direction"))
    assert float(row["timeout"]) == float(scenario["timeout_seconds"])
    assert row["min_speed"] == _shown(scenario.get("min_speed_kmh"))
