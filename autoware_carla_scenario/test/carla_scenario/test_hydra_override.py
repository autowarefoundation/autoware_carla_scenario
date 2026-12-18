"""quote_value: a string as a Hydra override value Hydra reads back unchanged."""

from __future__ import annotations

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from hydra.core.override_parser.overrides_parser import OverridesParser
from omegaconf import OmegaConf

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
    # OmegaConf interpolations, which a config reads resolved (#3665).
    "/a/${oc.env:HOME}/x",
    "/a/${now:%H}",
    "/a/${",
    "${",
    "$",
    "/a/$",
    "$${x}",
    "$\\{x}",
    "/a/\\${x}",
    "/a/\\\\${x}",
    "/a/\\\\\\${x}",
    "\\${",
    "\\$",
    "${x}\\",
    "${x}'",
    "it's ${x}\\",
    "\\'${x}",
    "a\\b${x}",
]


def _parsed(value: str) -> object:
    override = OverridesParser.create().parse_override(f"key={value}")
    return override.value()


def _read_back(value: str) -> object:
    """*value* as the override ``key=<value>`` sets it in a config, read
    back resolved: what Hydra's config loader does with an override."""
    cfg = OmegaConf.create({"key": None})
    OmegaConf.update(cfg, "key", _parsed(value), merge=True)
    return cfg.key  # resolved as it is read


@pytest.mark.parametrize("value", VALUES)
def test_hydra_reads_the_quoted_value_back(value: str) -> None:
    assert _read_back(quote_value(value)) == value


@pytest.mark.parametrize("value", VALUES)
def test_hydra_reads_the_always_quoted_value_back(value: str) -> None:
    assert _read_back(quote_value_always(value)) == value


@pytest.mark.parametrize("value", VALUES)
def test_a_composed_config_reads_the_quoted_value_back(
    value: str, tmp_path: Path
) -> None:
    (tmp_path / "config.yaml").write_text("key: null\n", encoding="utf-8")
    with initialize_config_dir(config_dir=str(tmp_path), version_base=None):
        cfg = compose("config", overrides=[f"key={quote_value(value)}"])
    assert cfg.key == value


def test_a_plain_value_stays_bare() -> None:
    assert quote_value("conf/map.yaml") == "conf/map.yaml"


@pytest.mark.parametrize("value", ["1", "2.0", "true", "null", "inf"])
def test_a_value_hydra_reads_as_no_string_is_quoted(value: str) -> None:
    assert quote_value(value) == f"'{value}'"
