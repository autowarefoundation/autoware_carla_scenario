"""An adversity's settings refuse a bool for a number, and a non-bool for a
bool, naming the field (#3286): ``"false"`` would switch an option on, and
``True`` read as 1."""

from __future__ import annotations

from typing import Any

import pytest

from autoware_carla_scenario.adversity.avoidance import AvoidanceSettings
from autoware_carla_scenario.adversity.checks import (
    check_bool,
    check_non_negative,
    check_positive,
)
from autoware_carla_scenario.adversity.construction import ConstructionSettings
from autoware_carla_scenario.adversity.idm import IdmParameters
from autoware_carla_scenario.adversity.nade import NadeSettings
from autoware_carla_scenario.adversity.triggers import TriggerThresholds


@pytest.mark.parametrize(
    ("settings", "field"),
    [
        (NadeSettings, "challenge_npcs"),
        (ConstructionSettings, "use_dynamic_spacing"),
    ],
)
@pytest.mark.parametrize("value", ["false", "true", 0, 1, None, 1.0])
def test_a_bool_field_takes_only_a_bool(settings: type, field: str, value: Any) -> None:
    with pytest.raises(ValueError, match=f"{field} must be True or False"):
        settings(**{field: value})


@pytest.mark.parametrize(
    ("settings", "field"),
    [
        (NadeSettings, "control_radius"),
        (NadeSettings, "max_is_probability"),
        (ConstructionSettings, "spacing"),
        (ConstructionSettings, "work_zone_offset"),
        (IdmParameters, "max_acceleration"),
        (IdmParameters, "minimum_gap"),
        (TriggerThresholds, "duration"),
        (TriggerThresholds, "rule_gain"),
        (AvoidanceSettings, "buffer"),
        (AvoidanceSettings, "avoid_probability"),
    ],
)
@pytest.mark.parametrize("value", [True, False, "1", None, [1.0]])
def test_a_number_field_refuses_a_bool_and_what_is_no_number(
    settings: type, field: str, value: Any
) -> None:
    with pytest.raises(ValueError, match=f"{field} must be a number"):
        settings(**{field: value})


def test_the_checks_still_take_numbers() -> None:
    check_positive("x", 1)
    check_positive("x", 0.5)
    check_non_negative("x", 0)
    check_bool("x", False)
    assert NadeSettings(challenge_npcs=True, control_radius=10).challenge_npcs
    assert ConstructionSettings(use_dynamic_spacing=True).use_dynamic_spacing


@pytest.mark.parametrize("mean", [True, "x", None])
def test_a_stop_crossing_wait_mean_must_be_a_number(mean: Any) -> None:
    with pytest.raises(ValueError, match=r"stop_crossing_wait\[0\] must be a number"):
        TriggerThresholds(stop_crossing_wait=(mean, 0.5))
