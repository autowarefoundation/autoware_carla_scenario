"""An unknown key of a block a run reads key by key is refused (#3579).

``server``, ``map``, ``ego``, ``entity``, ``background_traffic`` (and its
``source`` and ``sink``), ``rerun``, ``t4``, ``t4scene``, ``metrics`` and
``canvas`` were read key by key, so a misspelled key -- merged from a
scenario's YAML or set with ``++`` -- set nothing, and the run went on with
the default.  They are refused now, naming the key, as ``environment``'s are.
"""

from __future__ import annotations

import dataclasses
import itertools
from pathlib import Path

import pytest
import yaml
from omegaconf import OmegaConf

from autoware_carla_scenario.examples import conf as conf_package
from autoware_carla_scenario.examples import run
from autoware_carla_scenario.scenario_config import (
    EgoVehicleConfig,
    EntityConfig,
    MapConfig,
    ServerConfig,
)

_CONF_DIR = Path(conf_package.__file__).parent
_SCENARIOS = sorted(
    str(path.relative_to(_CONF_DIR / "scenario").with_suffix(""))
    for path in (_CONF_DIR / "scenario").rglob("*.yaml")
)
_REPO = Path(__file__).resolve().parents[3]
_TEMPLATE_CONF = (
    _REPO / "examples" / "scenario_package_template" / "src" / "my_scenario_package"
) / "conf"


def _block(name: str, value: object) -> dict:
    """``{a: {b: value}}`` for the block ``a.b``."""
    for part in reversed(name.split(".")):
        value = {part: value}
    return value  # type: ignore[return-value]


#: A misspelled key of each block, and the one it misspells.
_TYPOS = [
    ("server", "cooldown_second", "cooldown_seconds"),
    ("server", "max_tick_rate", "max_tick_rate_hz"),
    ("map", "xodr", "xodr_path"),
    ("ego", "spawn_lanelt_id", "spawn_lanelet_id"),
    ("entity", "spawn_retry_max", "spawn_retry_max_count"),
    ("background_traffic", "enable", "enabled"),
    ("background_traffic.source", "vehicles_per_minut", "vehicles_per_minute"),
    ("background_traffic.source", "speed_kph", "speed_kmh"),
    ("background_traffic.sink", "stop_after_second", "stop_after_seconds"),
    ("rerun", "enable", "enabled"),
    ("t4", "worker", "workers"),
    ("t4scene", "enable", "enabled"),
    ("metrics", "heavvy", "heavy"),
    ("canvas", "configs", "config"),
]


class TestTheKeys:
    @pytest.mark.parametrize(
        ("block", "config_cls"),
        [
            ("server", ServerConfig),
            ("map", MapConfig),
            ("ego", EgoVehicleConfig),
            ("entity", EntityConfig),
        ],
    )
    def test_a_block_with_a_dataclass_takes_its_fields(
        self, block: str, config_cls: type
    ) -> None:
        assert run.CONFIG_BLOCK_KEYS[block] == {
            field.name for field in dataclasses.fields(config_cls)
        }

    @pytest.mark.parametrize("block", sorted(run.CONFIG_BLOCK_KEYS))
    def test_the_shipped_config_declares_every_key(self, block: str) -> None:
        # Each key a block takes is declared by the shipped config, or the
        # config group that sets the block, so that a plain override of it
        # composes; and nothing it declares is refused.
        declared: set[str] = set()
        for path in [_CONF_DIR / "config.yaml", *_CONF_DIR.glob("*/*.yaml")]:
            if path.parent.name in ("scenario", "hydra"):
                continue
            document = yaml.safe_load(path.read_text()) or {}
            node = document
            for part in block.split("."):
                node = node.get(part) if isinstance(node, dict) else None
            if isinstance(node, dict):
                declared |= set(node)
        assert declared == run.CONFIG_BLOCK_KEYS[block]


class TestARefusal:
    @pytest.mark.parametrize(("block", "key", "meant"), _TYPOS)
    def test_a_misspelled_key_is_refused_naming_it(
        self, block: str, key: str, meant: str
    ) -> None:
        cfg = OmegaConf.create(_block(block, {key: 5}))
        with pytest.raises(ValueError) as caught:
            run.check_config_keys(cfg)
        assert str(caught.value).startswith(
            f"{block}.{key} is no {block} setting, got 5 "
            f"(did you mean {block}.{meant}?): the settings are "
        )
        assert ", ".join(sorted(run.CONFIG_BLOCK_KEYS[block])) in str(caught.value)

    def test_a_key_like_none_is_refused_without_a_guess(self) -> None:
        cfg = OmegaConf.create({"server": {"carla_root": "/opt/carla"}})
        with pytest.raises(
            ValueError,
            match=r"^server\.carla_root is no server setting, got '/opt/carla': "
            r"the settings are backend, ",
        ):
            run.check_config_keys(cfg)

    @pytest.mark.parametrize("block", sorted(run.CONFIG_BLOCK_KEYS))
    def test_every_known_key_is_taken(self, block: str) -> None:
        keys = run.CONFIG_BLOCK_KEYS[block]
        run.check_config_keys(OmegaConf.create(_block(block, dict.fromkeys(keys))))

    @pytest.mark.parametrize("value", [None, False, "", [], "${oc.env:NOPE,null}"])
    def test_a_block_that_is_no_mapping_is_left_to_its_reader(
        self, value: object
    ) -> None:
        for block in run.CONFIG_BLOCK_KEYS:
            run.check_config_keys(OmegaConf.create(_block(block, value)))

    def test_a_value_is_not_resolved(self) -> None:
        # A key is told by its name: a value interpolating what only a Hydra
        # job has is not read.
        cfg = OmegaConf.create(
            {"rerun": {"enabled": "${hydra:runtime.output_dir}", "strict": False}}
        )
        run.check_config_keys(cfg)
        cfg = OmegaConf.create({"rerun": {"enable": "${hydra:runtime.output_dir}"}})
        with pytest.raises(
            ValueError,
            match=r"^rerun\.enable is no rerun setting, got "
            r"'\$\{hydra:runtime\.output_dir\}'",
        ):
            run.check_config_keys(cfg)

    def test_a_disabled_block_is_checked_too(self) -> None:
        # rerun.enable: true left the recordings off without a word.
        cfg = OmegaConf.create({"rerun": {"enabled": False, "enable": True}})
        with pytest.raises(ValueError, match=r"^rerun\.enable is no rerun setting"):
            run.check_config_keys(cfg)

    @pytest.mark.parametrize(("block", "key", "meant"), _TYPOS)
    def test_a_run_is_refused_for_it_before_anything_is_built(
        self, block: str, key: str, meant: str
    ) -> None:
        # ++: Hydra's struct mode refuses a plain override of a key the
        # config does not declare, not one added.
        cfg = run._compose_config(
            "intersection_passing/left_turn", [f"++{block}.{key}=5"]
        )
        with pytest.raises(
            run.RunConfigError, match=rf"^{block}\.{key} is no {block} setting"
        ):
            run.check_run_config(cfg)

    def test_a_batch_names_the_case_refused(self) -> None:
        good = run._compose_config("intersection_passing/left_turn", [])
        bad = run._compose_config("intersection_passing/straight", ["++t4.mcp=true"])
        with pytest.raises(
            run.RunConfigError,
            match=r"^straight: t4\.mcp is no t4 setting, got True "
            r"\(did you mean t4\.mcap\?\)",
        ):
            run.check_batch_configs([good, bad], ["left_turn", "straight"])

    def test_a_key_a_scenario_yaml_merges_in_is_refused(self, tmp_path: Path) -> None:
        # The issue's reproduction: keys of a scenario's YAML are merged in
        # without Hydra's struct mode.
        (tmp_path / "scenario" / "typos").mkdir(parents=True)
        (tmp_path / "scenario" / "typos" / "cut_in.yaml").write_text(
            "# @package _global_\n"
            "defaults:\n"
            "  - /scenario/cut_in/left@_here_\n"
            "background_traffic:\n"
            "  enabled: true\n"
            "  source: {vehicles_per_minut: 0, speed_kmh: 50}\n"
        )
        cfg = run._compose_config(
            "typos/cut_in", [f"hydra.searchpath=[file://{tmp_path}]"]
        )
        with pytest.raises(
            run.RunConfigError,
            match=r"^background_traffic\.source\.vehicles_per_minut is no "
            r"background_traffic\.source setting, got 0 \(did you mean "
            r"background_traffic\.source\.vehicles_per_minute\?\)",
        ):
            run.check_run_config(cfg)


#: The config groups a run may select, each with every option it ships.
_GROUPS = {
    "server": ["localhost", "mini_carla"],
    "traffic": ["traffic_manager", "sumo", "hybrid", "none"],
    "map": ["nishishinjuku", "town10hd_opt"],
}


class TestEveryShippedConfig:
    @pytest.mark.parametrize("scenario", _SCENARIOS)
    def test_every_shipped_scenario_is_taken(self, scenario: str) -> None:
        for combo in itertools.product(*_GROUPS.values()):
            overrides = [f"{group}={option}" for group, option in zip(_GROUPS, combo)]
            run.check_config_keys(run._compose_config(scenario, overrides))

    @pytest.mark.parametrize(
        "overrides",
        [
            ["ego.entity=carla_driver", "driver=vision_pilot"],
            ["ego.entity=ros2", "ros2=visionpilot_safety_island"],
            ["ego.entity=hils"],
            ["ego.entity=autoware", "ego.native_autoware_interface=true"],
            ["launcher=slurm"],
            ["launcher=flyte"],
            [
                "background_traffic.enabled=true",
                "rerun.enabled=true",
                "t4.enabled=true",
                "t4scene.enabled=true",
                "metrics.heavy=false",
            ],
        ],
    )
    def test_every_shipped_group_is_taken(self, overrides: list[str]) -> None:
        cfg = run._compose_config("intersection_passing/left_turn", overrides)
        run.check_config_keys(cfg)

    def test_the_scenario_package_template_is_taken(self) -> None:
        cfg = run._compose_config(
            "reach_goal/default", [f"hydra.searchpath=[file://{_TEMPLATE_CONF}]"]
        )
        assert cfg.ego.initial_speed_kmh == 5.0
        run.check_config_keys(cfg)

    def test_a_slurm_task_s_overrides_are_taken(self) -> None:
        from autoware_carla_scenario.slurm.ports import PortSlot
        from autoware_carla_scenario.slurm.worker import worker_overrides

        cfg = run._compose_config("intersection_passing/left_turn", [])
        worker_overrides(cfg, PortSlot(index=2, base=20020))
        run.check_config_keys(cfg)
