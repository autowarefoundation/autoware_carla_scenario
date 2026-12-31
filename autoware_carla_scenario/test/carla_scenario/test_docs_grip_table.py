"""docs/odd.md's grip table reads as the default weather rules do (#4571): it
put road water 50 at about 4 mm/h, where the rules leave 54, and a flooded
road at 25 mm/h, where rain alone leaves about 95 at its median."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from autoware_carla_scenario.actions.environment import tire_friction_range
from autoware_carla_scenario.weather_rules import resolve_environment

_ODD = Path(__file__).resolve().parents[2] / "docs" / "odd.md"
_ROW = re.compile(
    r"^\| (?P<water>\d+) \((?P<name>\w+)\) "
    r"\| (?P<low>[\d.]+)-(?P<high>[\d.]+) \| (?P<rain>[^|]+) \|$"
)
_NUMBER = r"([\d.]+)"


def _rows() -> dict[int, dict[str, str]]:
    return {
        int(match["water"]): match.groupdict()
        for line in _ODD.read_text(encoding="utf-8").splitlines()
        if (match := _ROW.match(line))
    }


def _water(rate_mm_h: float) -> tuple[float, float]:
    """The wetness and standing water rain alone leaves, at the median."""
    environment = resolve_environment({"rainfall_rate_mm_h": rate_mm_h})
    return environment["wetness"], environment["precipitation_deposits"]


def test_the_table_has_the_rules_points() -> None:
    assert sorted(_rows()) == [0, 50, 100]


@pytest.mark.parametrize("water", [0, 50, 100])
def test_each_rows_grip_is_the_rules(water: int) -> None:
    row = _rows()[water]
    low, high = tire_friction_range(float(water), float(water))
    assert (float(row["low"]), float(row["high"])) == (
        pytest.approx(low),
        pytest.approx(high),
    )


def test_the_wet_rows_rainfall_leaves_its_water() -> None:
    rain = _rows()[50]["rain"]
    rate = re.search(rf"{_NUMBER} mm/h", rain)
    wetness = re.search(rf"wetness {_NUMBER}", rain)
    deposits = re.search(rf"standing water {_NUMBER}", rain)
    assert rate and wetness and deposits, rain
    left = _water(float(rate[1]))
    assert left == (
        pytest.approx(float(wetness[1])),
        pytest.approx(float(deposits[1])),
    )
    assert max(left) == pytest.approx(50.0)


def test_rain_alone_does_not_flood_the_road() -> None:
    rain = _rows()[100]["rain"]
    assert rain.startswith("none"), rain
    most = re.search(rf"at most about {_NUMBER}", rain)
    assert most, rain
    for rate in (25.0, 30.0, 100.0):
        assert max(_water(rate)) == pytest.approx(float(most[1]), abs=0.5)


def test_the_prose_under_the_table_reads_as_the_rules() -> None:
    text = " ".join(_ODD.read_text(encoding="utf-8").split())
    match = re.search(
        rf"from {_NUMBER} mm/h on it leaves a wetness of {_NUMBER} and standing "
        rf"water of {_NUMBER}, a grip of {_NUMBER}-{_NUMBER} \(at {_NUMBER} mm/h, "
        rf"moderate rain, the water is {_NUMBER} and the grip {_NUMBER}-{_NUMBER}\)",
        text,
    )
    assert match, "docs/odd.md lost the paragraph under the grip table"
    heavy, wetness, deposits, low, high, moderate, water, mlow, mhigh = (
        float(group) for group in match.groups()
    )
    assert _water(heavy) == (
        pytest.approx(wetness, abs=0.05),
        pytest.approx(deposits, abs=0.05),
    )
    assert tire_friction_range(wetness, deposits) == (
        pytest.approx(low, abs=0.005),
        pytest.approx(high, abs=0.005),
    )
    left = _water(moderate)
    assert max(left) == pytest.approx(water, abs=0.5)
    assert tire_friction_range(*left) == (
        pytest.approx(mlow, abs=0.005),
        pytest.approx(mhigh, abs=0.005),
    )
