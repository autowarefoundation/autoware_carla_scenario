"""The ``traffic=sumo`` demand options the group declares at their defaults
(#3372), and the scenario hash they leave as it was."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any, cast

import pytest
import yaml
from hydra import compose, initialize_config_dir
from hydra.errors import ConfigCompositionException
from omegaconf import OmegaConf

from autoware_carla_scenario.examples import conf as conf_package
from autoware_carla_scenario.scenario_hash import SUMO_DEMAND_DEFAULTS, scenario_hash
from autoware_carla_scenario.traffic.sumo.config import (
    AmbientTrafficConfig,
    BicycleConfig,
    PedestrianConfig,
    SumoBackendConfig,
)

CLASS = "pkg.CutInScenario"

_CONF = Path(conf_package.__file__).parent.resolve()

_GROUPS: dict[str, Any] = {
    "ambient": AmbientTrafficConfig,
    "pedestrians": PedestrianConfig,
    "bicycles": BicycleConfig,
}

#: The eight options, as dotted keys below ``traffic.options``.
_KEYS = [f"{group}.{key}" for (group, key), _ in SUMO_DEMAND_DEFAULTS]

#: A value other than each option's default.
_OTHER: dict[str, Any] = {
    "ambient.period_s": 2.5,
    "ambient.end_s": 600.0,
    "ambient.fringe_factor": 1.5,
    "ambient.use_safe_weights": False,
    "pedestrians.period_s": 4.0,
    "pedestrians.end_s": 120.0,
    "bicycles.period_s": 8.0,
    "bicycles.end_s": 60.0,
}


def _config(traffic: dict[str, Any]) -> dict[str, Any]:
    return {
        "seed": 0,
        "scenario": {"name": "cut_in", "cut_in_distance_m": 12.0},
        "map": {"name": "Town10HD_Opt"},
        "ego": {"spawn_lanelet_id": 242, "spawn_s": 25.0},
        "traffic": traffic,
    }


def _compose(overrides: list[str]) -> Any:
    with initialize_config_dir(config_dir=str(_CONF), version_base=None):
        return compose(config_name="config", overrides=overrides)


def _container(node: Any) -> dict[str, Any]:
    container = OmegaConf.to_container(node, resolve=True)
    assert isinstance(container, dict)
    return cast(dict[str, Any], container)


def _traffic_hash(overrides: list[str]) -> str:
    """The hash of a run of the shipped config with *overrides*, of its
    ``traffic`` section (the rest of the shipped config is not this test's)."""
    cfg = _compose(["traffic=sumo", *overrides])
    return scenario_hash(_config(_container(cfg.traffic)), CLASS)


def test_the_defaults_are_the_configs_and_the_groups() -> None:
    declared = yaml.safe_load((_CONF / "traffic" / "sumo.yaml").read_text())
    options = declared["traffic"]["options"]
    for (group, key), default in SUMO_DEMAND_DEFAULTS:
        fields = {field.name: field for field in dataclasses.fields(_GROUPS[group])}
        assert fields[key].default == default, f"{group}.{key}"
        assert type(fields[key].default) is type(default), f"{group}.{key}"
        assert options[group][key] == default, f"sumo.yaml's {group}.{key}"


# ---------------------------------------------------------------------------
# Pinned: master's hashes before #3372 (the options undeclared, set with +)
# ---------------------------------------------------------------------------

#: The ``traffic=sumo`` demand master's group declared, tm_port aside.
_OPTIONS: dict[str, Any] = {
    "tm_port": 8100,
    "ambient": {"enabled": False, "vehicles_per_hour": 900},
    "pedestrians": {"enabled": False, "persons_per_hour": 600},
    "bicycles": {"enabled": False, "bicycles_per_hour": 300},
}

_BASE = "7704b341470c4412976bf6e3799ef97812003551993e5908028e59745a9043da"


def _with(options: dict[str, Any], dotted: str, value: Any) -> dict[str, Any]:
    group, key = dotted.split(".")
    return {**options, group: {**options[group], key: value}}


def _defaults(options: dict[str, Any]) -> dict[str, Any]:
    for (group, key), default in SUMO_DEMAND_DEFAULTS:
        options = _with(options, f"{group}.{key}", default)
    return options


def test_a_run_without_the_options_hashes_as_it_did() -> None:
    assert scenario_hash(_config({"backend": "sumo", "options": _OPTIONS}), CLASS) == (
        _BASE
    )


def test_the_options_declared_at_their_defaults_hash_as_absent_ones() -> None:
    for (group, key), default in SUMO_DEMAND_DEFAULTS:
        dotted = f"{group}.{key}"
        options = _with(_OPTIONS, dotted, default)
        traffic = {"backend": "sumo", "options": options}
        assert scenario_hash(_config(traffic), CLASS) == _BASE, dotted
    traffic = {"backend": "sumo", "options": _defaults(_OPTIONS)}
    assert scenario_hash(_config(traffic), CLASS) == _BASE
    # 3600 and 5 as YAML writes an int: the same numbers.
    whole = _with(_with(_OPTIONS, "ambient.end_s", 3600), "ambient.fringe_factor", 5)
    assert scenario_hash(_config({"backend": "sumo", "options": whole}), CLASS) == (
        _BASE
    )


#: Master's hash of each ``+traffic.options.<key>=<_OTHER's value>``.
_PINNED: dict[str, str] = {
    "ambient.period_s": (
        "6bbdfdf5c812d45949d4b791184ed2142065136ac90b4175dc699b5a0647e521"
    ),
    "ambient.end_s": (
        "d31c6212a748f39e9da98603c285a028e84b05d3e81c70a36e27ccff0a960b16"
    ),
    "ambient.fringe_factor": (
        "dd2c24dee7077bd78d221bb2c1a3ffe6f37a362f27cb805a498f8b879d7b7424"
    ),
    "ambient.use_safe_weights": (
        "5fbc7158db2890da1e5acae484e59462715b7485c0908ee046479d85bc4e9ee2"
    ),
    "pedestrians.period_s": (
        "f7c52a4d24835865af90d510e6ca0c5289c0c2a3f704e8c36ae8e2f2a5d8ebe0"
    ),
    "pedestrians.end_s": (
        "7f205b0c5af4af3b4f35f1ea4bc93aff19a39583b58b76cf903d2f51580d25d3"
    ),
    "bicycles.period_s": (
        "bdefbdcad90bb5c4255638966852fc29f06fda9e7c647bbb45377e6107695f02"
    ),
    "bicycles.end_s": (
        "1cad6b207044a0792b03a7752d10e5aabdb5084f57fb0f48b435e1eead0d7b94"
    ),
}


@pytest.mark.parametrize("dotted", _KEYS)
def test_a_value_of_its_own_hashes_as_it_did(dotted: str) -> None:
    value = _OTHER[dotted]
    before = scenario_hash(
        _config({"backend": "sumo", "options": _with(_OPTIONS, dotted, value)}),
        CLASS,
    )
    assert before == _PINNED[dotted]
    # The same run with the others declared at their defaults.
    now = _with(_defaults(_OPTIONS), dotted, value)
    assert scenario_hash(_config({"backend": "sumo", "options": now}), CLASS) == (
        before
    )
    assert before != _BASE


def test_a_value_of_another_type_is_not_its_default() -> None:
    """``1`` for ``True``, ``"true"``, ``0``: digested as written, as before."""
    for dotted, value in (
        ("ambient.use_safe_weights", 1),
        ("ambient.use_safe_weights", "true"),
        ("ambient.period_s", 0),
        ("ambient.end_s", True),
        ("ambient.end_s", None),
    ):
        options = _with(_OPTIONS, dotted, value)
        traffic = {"backend": "sumo", "options": options}
        assert scenario_hash(_config(traffic), CLASS) != _BASE, (dotted, value)


def test_only_a_sumo_backends_options_are_normalised() -> None:
    def digest(options: dict[str, Any]) -> str:
        return scenario_hash(
            _config({"backend": "my_simulator", "options": options}), CLASS
        )

    assert digest(_defaults(_OPTIONS)) != digest(_OPTIONS)


# ---------------------------------------------------------------------------
# The shipped group
# ---------------------------------------------------------------------------

#: Master's hash of the shipped ``traffic=sumo`` traffic section.
_SHIPPED = "1ec63815fafab6a3edceea6470a27b49f9f754bcd1b7311ae80968e496e00afd"

#: Master's hash of the shipped section with ``+traffic.options.<key>=...``.
_SHIPPED_PINNED: dict[str, str] = {
    "ambient.period_s": (
        "f115ed964b3bb52f9192a7b74577412572fd7efdda8b011476c1820b3ca0dfca"
    ),
    "ambient.end_s": (
        "f5db1e920ab37a7f5fda59d230c54277c5cd31712da315ed50f4937fdf592210"
    ),
    "ambient.fringe_factor": (
        "ef88833f8cf01d77fcd843a21de2d8fdd1d4967d5d31fdb94e83f05ed1d9ddc9"
    ),
    "ambient.use_safe_weights": (
        "4d06f3fbca7539ba375906732e1b8adb68c87ef74422e18c95eaee87e206fb46"
    ),
    "pedestrians.period_s": (
        "cb48f6118ae6f7f9428b27ec079a64fd36af07768fb40b91ac352e2667fd96ee"
    ),
    "pedestrians.end_s": (
        "52e3689cc8157d9449eee1b7c53813f63e51ebee84175d83faaa708c0a959fe8"
    ),
    "bicycles.period_s": (
        "393513d0138fcd3c09ba64113b0ffb7a96ffd2bcb27e3062c17a12ffc55d6a63"
    ),
    "bicycles.end_s": (
        "382e3e04636c463ead3e0fad4a8aa05b7f68802e093282400f7e59b24f64910a"
    ),
}


def test_the_shipped_group_hashes_as_it_did() -> None:
    assert _traffic_hash([]) == _SHIPPED


@pytest.mark.parametrize("dotted", _KEYS)
def test_an_option_is_set_without_a_plus(dotted: str) -> None:
    """``traffic.options.<key>=...`` was refused (``Could not override``);
    it hashes as master's ``+traffic.options.<key>=...`` did."""
    value = _OTHER[dotted]
    cfg = _compose(["traffic=sumo", f"traffic.options.{dotted}={value}"])
    group, key = dotted.split(".")
    assert cfg.traffic.options[group][key] == value
    parsed = SumoBackendConfig.from_mapping(_container(cfg.traffic.options))
    assert getattr(getattr(parsed, group), key) == value
    assert (
        _traffic_hash([f"traffic.options.{dotted}={value}"])
        == (_SHIPPED_PINNED[dotted])
    )


def test_a_leading_plus_is_refused_now_the_options_are_declared() -> None:
    """As Hydra refuses ``+`` on any declared key: ``++`` sets it either way."""
    with pytest.raises(ConfigCompositionException, match="Could not append"):
        _compose(["traffic=sumo", "+traffic.options.ambient.use_safe_weights=false"])
    cfg = _compose(["traffic=sumo", "++traffic.options.ambient.use_safe_weights=false"])
    assert cfg.traffic.options.ambient.use_safe_weights is False


def test_the_declared_options_parse_as_absent_ones() -> None:
    cfg = _compose(["traffic=sumo"])
    declared = _container(cfg.traffic.options)
    absent: dict[str, Any] = {
        key: (
            {
                name: item
                for name, item in value.items()
                if (key, name) not in dict(SUMO_DEMAND_DEFAULTS)
            }
            if key in _GROUPS
            else value
        )
        for key, value in declared.items()
    }
    assert SumoBackendConfig.from_mapping(declared) == (
        SumoBackendConfig.from_mapping(absent)
    )


@pytest.mark.parametrize("group", sorted(_GROUPS))
def test_a_null_option_is_its_default(group: str) -> None:
    """``period_s: null`` is no period, ``end_s: null`` the default span."""
    cls = _GROUPS[group]
    null = cls.from_mapping({"period_s": None, "end_s": None})
    assert null == cls.from_mapping({}) == cls()
    assert null.period_s is None
    assert null.end_s == 3600.0
