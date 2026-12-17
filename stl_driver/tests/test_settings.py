# SPDX-License-Identifier: Apache-2.0
"""A settings mapping changes the fields it names and keeps the rest.

The runtime passes a settings file's ``config`` as is (``driver.policy_settings``
in autoware_carla_scenario, ``stl-driver serve --settings``), so a mistake in it
is refused by name rather than ignored.
"""

from __future__ import annotations

import pytest

from stl_driver.config import OptimizerConfig, STLDriverConfig, config_from_mapping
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
        # A field that defaults to None is typed by its annotation, and a
        # string field by its default -- `device` too, which is still read
        # from a settings file but ignored.
        ({"optimizer": {"time_budget_s": "0.05"}}, r"config.optimizer.time_budget_s must be"),
        ({"optimizer": {"time_budget_s": True}}, r"config.optimizer.time_budget_s must be"),
        ({"optimizer": {"device": 7}}, r"config.optimizer.device must be str"),
        ({"optimizer": {"device": None}}, r"config.optimizer.device must be str"),
        ({"optimizer": {"n_samples": None}}, r"config.optimizer.n_samples must be a number"),
        # A number that does not convert is refused by name, not as OverflowError.
        ({"optimizer": {"seed": float("inf")}}, r"config.optimizer.seed must be a finite"),
        ({"optimizer": {"seed": float("nan")}}, r"config.optimizer.seed must be a finite"),
        ({"optimizer": {"seed": 10**400}}, r"config.optimizer.seed must be from"),
        ({"optimizer": {"seed": 2**64}}, r"config.optimizer.seed must be from"),
        ({"optimizer": {"seed": -(2**63) - 1}}, r"config.optimizer.seed must be from"),
        ({"cruise_speed_mps": 10**400}, r"config.cruise_speed_mps must be a finite"),
        # And `OptimizerConfig` checks its ranges.
        (
            {"optimizer": {"time_budget_s": float("nan")}},
            r"config.optimizer.time_budget_s must be positive",
        ),
        ({"optimizer": {"time_budget_s": 0.0}}, r"config.optimizer.time_budget_s must be positive"),
        (
            {"optimizer": {"torch_threads": -3}},
            r"config.optimizer.torch_threads must be at least 1",
        ),
        ({"optimizer": {"torch_threads": 0}}, r"torch_threads must be at least 1"),
        ({"optimizer": {"n_samples": 0}}, r"n_samples must be at least 1"),
        ({"optimizer": {"n_refine_seeds": 0}}, r"n_refine_seeds must be at least 1"),
        ({"optimizer": {"n_refine_steps": -1}}, r"n_refine_steps must not be negative"),
        ({"optimizer": {"n_reported_candidates": -5}}, r"n_reported_candidates must not be"),
        ({"optimizer": {"learning_rate": -0.1}}, r"learning_rate must be finite"),
        ({"optimizer": {"learning_rate": float("nan")}}, r"learning_rate must be finite"),
        ({"optimizer": {"fallback_window_s": float("inf")}}, r"fallback_window_s must be"),
        ({"optimizer": {"continuity_margin": -0.3}}, r"continuity_margin must be"),
        ({"optimizer": {"temperature_start": 0.0}}, r"temperature_start must be positive"),
        ({"optimizer": {"temperature_end": float("nan")}}, r"temperature_end must be positive"),
        # Range errors name the dotted key, whichever dataclass raises them.
        ({"limits": {"max_accel_mps2": -1.0}}, r"config.limits.max_accel_mps2 must be positive"),
        ({"horizon": {"n_steps": 0}}, r"config.horizon.n_steps must be positive"),
        ({"signalling": {"off_deg": 170.0}}, r"config.signalling: need 0 < off_deg"),
    ],
)
def test_a_mistake_is_refused_by_name(mapping, match):
    with pytest.raises(ValueError, match=match):
        config_from_mapping(mapping)


def test_the_optimizer_takes_what_it_supports():
    optimizer = config_from_mapping(
        {
            "optimizer": {
                "time_budget_s": 0.06,
                "device": "auto",
                "seed": 7.0,
                "n_refine_steps": 0,
                "n_reported_candidates": 0,
                "learning_rate": 0,
                "continuity_margin": 0,
                "fallback_window_s": 0,
            }
        }
    ).optimizer
    assert optimizer.time_budget_s == 0.06
    assert optimizer.seed == 7
    assert isinstance(optimizer.seed, int)
    assert (optimizer.n_refine_steps, optimizer.n_reported_candidates) == (0, 0)
    assert optimizer.learning_rate == 0.0
    # The whole range torch's seeding took, with no detour through float; a
    # negative seed is the unsigned number with its bits, as torch read it.
    assert config_from_mapping({"optimizer": {"seed": 2**64 - 1}}).optimizer.seed == 2**64 - 1
    assert config_from_mapping({"optimizer": {"seed": -(2**63)}}).optimizer.seed == 2**63
    assert config_from_mapping({"optimizer": {"seed": -1}}).optimizer.seed == 2**64 - 1
    # `device` (like `torch_threads` and `compile_search`) is still accepted.
    config_from_mapping({"optimizer": {"device": "cuda:1", "torch_threads": 2}})
    # An integer budget is a number like any other, and null clears one.
    budgeted = config_from_mapping({"optimizer": {"time_budget_s": 1}})
    assert budgeted.optimizer.time_budget_s == 1.0
    assert isinstance(budgeted.optimizer.time_budget_s, float)
    cleared = config_from_mapping({"optimizer": {"time_budget_s": None}}, budgeted)
    assert cleared.optimizer.time_budget_s is None


def test_the_defaults_are_valid():
    assert OptimizerConfig() == STLDriverConfig().optimizer


def test_a_policy_takes_a_settings_mapping_as_its_config():
    policy = EgoPolicy(config={"limits": {"max_accel_mps2": 1.0}}, cruise_speed_mps=6.0)
    assert policy.config.limits.max_accel_mps2 == 1.0
    assert policy.config.cruise_speed_mps == 6.0
