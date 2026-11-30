"""Every example scenario YAML lists every field of its config class (#1317).

Hydra composes ``examples/conf`` in struct mode with no schema registered for
``scenario``, so a ``scenario.<key>=`` override of a field the YAML leaves out
fails ("Could not override ... use +") although the config class has it and
the docs tell users to set it.  Each ``conf/scenario/**/*.yaml`` therefore
lists every field of the config class its ``scenario.name`` names
(``examples/configs.py``), and the overrides the docs show compose.
"""

from __future__ import annotations

import dataclasses
import inspect
import re
from pathlib import Path
from typing import Any

import pytest
import yaml
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf

import autoware_carla_scenario.examples as examples_package
from autoware_carla_scenario.examples import configs

_CONF = Path(examples_package.__file__).parent / "conf"
_SCENARIO_DIR = _CONF / "scenario"

#: Each example config class by the ``name`` it defaults to, which is the
#: name it is registered under (``examples/run.py``).
_CONFIG_CLASSES: dict[str, type] = {
    str(cls.__dataclass_fields__["name"].default): cls
    for _, cls in inspect.getmembers(configs, inspect.isclass)
    if dataclasses.is_dataclass(cls)
    and cls.__module__ == configs.__name__
    and "name" in cls.__dataclass_fields__
}

_SCENARIOS = sorted(
    path.relative_to(_SCENARIO_DIR).with_suffix("").as_posix()
    for path in _SCENARIO_DIR.rglob("*.yaml")
)


def _scenario_block(scenario: str) -> dict[str, Any]:
    document = yaml.safe_load((_SCENARIO_DIR / f"{scenario}.yaml").read_text())
    block = document["scenario"]
    assert isinstance(block, dict)
    return block


def _compose(scenario: str, overrides: list[str]) -> Any:
    GlobalHydra.instance().clear()
    try:
        with initialize_config_dir(config_dir=str(_CONF), version_base=None):
            return compose(
                config_name="config", overrides=[f"scenario={scenario}", *overrides]
            )
    finally:
        GlobalHydra.instance().clear()


def test_the_example_scenarios_and_config_classes_are_found() -> None:
    assert "pedestrian_dart_out/pedestrian_dart_out" in _SCENARIOS
    assert len(_SCENARIOS) >= 20
    assert {
        "intersection_passing",
        "traffic_light_compliance",
        "lane_change",
        "pedestrian_dart_out",
        "cut_in",
        "temporary_stop",
        "adversity",
    } <= set(_CONFIG_CLASSES)


@pytest.mark.parametrize("scenario", _SCENARIOS)
def test_every_config_field_is_in_the_yaml(scenario: str) -> None:
    block = _scenario_block(scenario)
    config_cls = _CONFIG_CLASSES[block["name"]]
    fields = [f.name for f in dataclasses.fields(config_cls)]
    missing = [name for name in fields if name not in block]
    unknown = [key for key in block if key not in fields]
    assert not missing, (
        f"{scenario}.yaml leaves out {config_cls.__name__} fields {missing}: "
        "a scenario.<key>= override of them does not compose. List each with "
        "its default (null for an Optional one)."
    )
    assert not unknown, f"{scenario}.yaml sets unknown keys {unknown}"


@pytest.mark.parametrize("scenario", _SCENARIOS)
def test_the_composed_scenario_builds_its_config(scenario: str) -> None:
    cfg = _compose(scenario, [])
    block = OmegaConf.to_container(cfg.scenario, resolve=True)
    assert isinstance(block, dict)
    _CONFIG_CLASSES[str(block["name"])](**{str(k): v for k, v in block.items()})


#: The ``scenario.<key>=`` overrides the docs and tools show for fields the
#: YAMLs used to leave out (#1317).
_DOCUMENTED_OVERRIDES: list[tuple[str, list[str]]] = [
    (
        "pedestrian_dart_out/pedestrian_dart_out",
        [
            "scenario.turn_back_ttc_s=1.5",
            "scenario.turn_back_distance_m=8.0",
            "scenario.turn_back_within_m=1.0",
            "scenario.walker_type=walker.pedestrian.0001",
        ],
    ),
    ("adversity/brake_check", ["scenario.ego_speed_kmh=30"]),
    (
        "intersection_passing/left_turn",
        [
            "scenario.turn_indicator_before_m=30",
            "scenario.turn_indicator_grace_seconds=1.0",
            "scenario.max_steering_reversals=3",
            "scenario.max_turn_indicator_changes=3",
            "scenario.min_speed_kmh=3.0",
        ],
    ),
    (
        "traffic_light_compliance/traffic_light_compliance",
        [
            "scenario.stop_line_distance_m=10",
            "scenario.timeout_after_green_seconds=10",
            "scenario.moving_speed_kmh=15.0",
        ],
    ),
    ("cut_in/left", ["scenario.npc_vehicle_type=vehicle.tesla.model3"]),
]


@pytest.mark.parametrize(("scenario", "overrides"), _DOCUMENTED_OVERRIDES)
def test_the_documented_overrides_compose(scenario: str, overrides: list[str]) -> None:
    cfg = _compose(scenario, overrides)
    for override in overrides:
        key, _, value = override.partition("=")
        assert OmegaConf.select(cfg, key) == yaml.safe_load(value), override


# ---------------------------------------------------------------------------
# docs/usage.md's "Shipped" column is what the YAMLs ship (#2672)
# ---------------------------------------------------------------------------

_USAGE = Path(__file__).resolve().parents[2] / "docs" / "usage.md"

#: Each "Supported Scenarios" section of docs/usage.md with a parameter table,
#: and the scenario directories its configs are in.
_USAGE_SECTIONS: dict[str, tuple[str, ...]] = {
    "Intersection Passing": ("intersection_passing",),
    "Lane Change": ("lane_change", "lane_change_fail"),
    "Traffic Light Compliance": ("traffic_light_compliance",),
    "Temporary Stop": ("temporary_stop",),
    "Cut-in": ("cut_in",),
    "Pedestrian Dart-out": ("pedestrian_dart_out",),
}


def _shipped_cells(section: str) -> dict[str, str]:
    """Each ``scenario.<key>`` row of *section*'s parameter table, by key, and
    its Shipped cell."""
    text = _USAGE.read_text(encoding="utf-8")
    start = text.index(f"\n#### {section}\n")
    end = text.find("\n#### ", start + 1)
    cells: dict[str, str] = {}
    for line in text[start:end].splitlines():
        # A cell's own pipes are escaped (``float \| null``).
        row = [cell.strip() for cell in re.split(r"(?<!\\)\|", line)[1:-1]]
        if len(row) == 5 and row[0].startswith("`scenario."):
            cells[row[0].strip("`").removeprefix("scenario.")] = row[3]
    return cells


def _shown(value: Any) -> str:
    """*value* as a Shipped cell shows it."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return f"`{str(value).lower()}`"
    if isinstance(value, str):
        return f'`"{value}"`'
    return f"`{value!r}`"


@pytest.mark.parametrize("section", sorted(_USAGE_SECTIONS))
def test_the_usage_shipped_column_is_what_the_yamls_ship(section: str) -> None:
    """A key every config ships with one value shows that value, never the
    "—" that read as unset (``moving_speed_kmh``, ``merging_time_seconds``
    and ``speed_check_delay_seconds`` did), unless it points to the configs'
    table above it ("per config"); a key the configs ship with different
    values says so (#2672)."""
    cells = _shipped_cells(section)
    assert cells, f"no parameter table under #### {section}"
    scenarios = [
        s for s in _SCENARIOS if s.split("/", 1)[0] in _USAGE_SECTIONS[section]
    ]
    assert scenarios
    blocks = [_scenario_block(s) for s in scenarios]
    for key, cell in cells.items():
        values = [block[key] for block in blocks]
        if cell.startswith("per config"):
            continue
        if all(value == values[0] for value in values):
            assert cell == _shown(values[0]), (
                f"docs/usage.md ({section}) shows scenario.{key} shipped as "
                f"{cell}, but {', '.join(scenarios)} ship {_shown(values[0])}"
            )
        else:
            assert "else" in cell, (
                f"docs/usage.md ({section}) shows scenario.{key} shipped as "
                f"{cell}, but the configs ship different values {values}"
            )
