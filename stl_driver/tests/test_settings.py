# SPDX-License-Identifier: Apache-2.0
"""A settings mapping changes the fields it names and keeps the rest.

The runtime passes a settings file's ``config`` as is (``driver.policy_settings``
in autoware_carla_scenario, ``stl-driver serve --settings``), so a mistake in it
is refused by name rather than ignored.
"""

from __future__ import annotations

import pytest

from stl_driver.config import STLDriverConfig, config_from_mapping
from stl_driver.policy import EgoPolicy


def test_the_fields_named_change_and_the_rest_are_kept():
    config = config_from_mapping(
        {"cruise_speed_mps": 11, "limits": {"max_accel_mps2": 1.0, "max_jerk_mps3": 2}}
    )
    default = STLDriverConfig()
    assert config.cruise_speed_mps == 11.0
    assert isinstance(config.cruise_speed_mps, float)
    assert config.limits.max_accel_mps2 == 1.0
    assert config.limits.max_jerk_mps3 == 2.0
    assert config.limits.max_decel_mps2 == default.limits.max_decel_mps2
    assert config.horizon == default.horizon


def test_a_base_is_changed_rather_than_the_defaults():
    base = config_from_mapping({"cruise_speed_mps": 5.0})
    config = config_from_mapping({"optimizer": {"n_samples": 32}}, base)
    assert (config.cruise_speed_mps, config.optimizer.n_samples) == (5.0, 32)


@pytest.mark.parametrize(
    ("mapping", "match"),
    [
        ({"cruise_speed": 5.0}, r"config.cruise_speed is no setting"),
        ({"limits": {"max_acel_mps2": 1.0}}, r"config.limits.max_acel_mps2 is no setting"),
        ({"limits": 1.0}, r"config.limits must be a mapping"),
        ({"cruise_speed_mps": {"x": 1}}, r"config.cruise_speed_mps must be a number"),
        ({"cruise_speed_mps": True}, r"config.cruise_speed_mps must be float"),
        ({"optimizer": {"n_samples": 3.5}}, r"must be a whole number"),
        ({"optimizer": {"compile_search": 1}}, r"compile_search must be bool"),
        ({"limits": {"max_accel_mps2": -1.0}}, r"max_accel_mps2"),
    ],
)
def test_a_mistake_is_refused_by_name(mapping, match):
    with pytest.raises(ValueError, match=match):
        config_from_mapping(mapping)


def test_a_policy_takes_a_settings_mapping_as_its_config():
    policy = EgoPolicy(config={"limits": {"max_accel_mps2": 1.0}}, cruise_speed_mps=6.0)
    assert policy.config.limits.max_accel_mps2 == 1.0
    assert policy.config.cruise_speed_mps == 6.0
