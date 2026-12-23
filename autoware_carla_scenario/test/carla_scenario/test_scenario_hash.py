"""The digest of a concrete scenario (autoware_carla_scenario.scenario_hash)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import typesafe_carla.carla as carla
from omegaconf import OmegaConf

from autoware_carla_scenario import BaseScenario, EgoConfig, SpawnTransform
from autoware_carla_scenario.scenario_hash import (
    OTHER_SECTIONS,
    SCENARIO_SECTIONS,
    SCENARIO_SETTINGS,
    scenario_hash,
)

CLASS = "pkg.CutInScenario"


def _config(**changes: Any) -> dict[str, Any]:
    config: dict[str, Any] = {
        "seed": 0,
        "server": {"host": "localhost", "port": 2000},
        "traffic_manager": {"port": 8100},
        "rerun": {"enabled": False},
        "scenario": {"name": "cut_in", "cut_in_distance_m": 12.0},
        "map": {"name": "Town10HD_Opt"},
        "ego": {"spawn_lanelet_id": 242, "spawn_s": 25.0},
        "background_traffic": {"seed": 5, "source": {"initial_vehicles": 3}},
        "traffic": {"backend": "sumo", "options": {"tm_port": 8100}},
        "autoware": {"address": "localhost:50051"},
    }
    config.update(changes)
    return config


def test_every_section_of_the_runs_config_is_hashed_or_not() -> None:
    # A section added to the config has to be put on one side: left out of
    # both, runs differing in it would pass as rollouts of one scenario.
    import autoware_carla_scenario.examples as examples

    config = OmegaConf.load(Path(examples.__file__).parent / "conf" / "config.yaml")
    sections = {str(key) for key in config if key != "defaults"}
    for default in config.defaults:
        if isinstance(default, str):
            continue  # _self_
        # Hydra's own groups (`override hydra/help: ...`) are no section.
        groups = (str(key).removeprefix("override ") for key in default)
        sections.update(group for group in groups if not group.startswith("hydra"))
    assert not set(SCENARIO_SECTIONS) & set(OTHER_SECTIONS)
    assert sections <= set(SCENARIO_SECTIONS) | set(OTHER_SECTIONS), sorted(
        sections - set(SCENARIO_SECTIONS) - set(OTHER_SECTIONS)
    )


def test_the_hash_is_a_sha256_hex_digest() -> None:
    digest = scenario_hash(_config(), CLASS)
    assert len(digest) == 64
    assert int(digest, 16) >= 0


def test_the_seed_is_not_part_of_it() -> None:
    assert "seed" not in SCENARIO_SECTIONS
    assert scenario_hash(_config(seed=1), CLASS) == scenario_hash(
        _config(seed=2), CLASS
    )


def test_where_a_run_connects_is_not_part_of_it() -> None:
    # What a SLURM task moves to its own slot: ports, addresses, ROS domains.
    moved = _config(
        server={"host": "node7", "port": 2004},
        traffic_manager={"port": 8104},
        traffic={"backend": "sumo", "options": {"tm_port": 8104}},
        autoware={"address": "localhost:50055"},
        environment={"launcher": {"ros_domain_ids": [3], "ROS_DOMAIN_ID": "3"}},
    )
    base = _config(
        environment={"launcher": {"ros_domain_ids": [0], "ROS_DOMAIN_ID": "0"}}
    )
    assert scenario_hash(moved, CLASS) == scenario_hash(base, CLASS)


def test_how_a_run_is_recorded_is_not_part_of_it() -> None:
    assert scenario_hash(_config(rerun={"enabled": True}), CLASS) == scenario_hash(
        _config(), CLASS
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"scenario": {"name": "cut_in", "cut_in_distance_m": 15.0}},
        {"map": {"name": "Town01"}},
        {"ego": {"spawn_lanelet_id": 242, "spawn_s": 30.0}},
        {"background_traffic": {"seed": 6, "source": {"initial_vehicles": 3}}},
        {"traffic": {"backend": "traffic_manager", "options": {"tm_port": 8100}}},
        {"odd_case": "case-3"},
        {"environment": {"fog_density": 40.0}},
        {"controls": {"npc_speed": 30.0}},
    ],
)
def test_what_is_simulated_is_part_of_it(changes: dict[str, Any]) -> None:
    assert scenario_hash(_config(**changes), CLASS) != scenario_hash(_config(), CLASS)


def test_the_fog_density_scale_is_part_of_it_once_set() -> None:
    """server.fog_density_scale scales how thick the environment's fog
    renders, LiDAR fog included (#2300): runs that differ in it are not
    rollouts of one scenario.  The rest of server is still left out, and an
    unset scale (null, the server's own) keeps the digest it had before."""
    assert ("server", "fog_density_scale") in SCENARIO_SETTINGS
    base = scenario_hash(_config(), CLASS)
    unset = {"host": "localhost", "port": 2000, "fog_density_scale": None}
    assert scenario_hash(_config(server=unset), CLASS) == base

    def scaled(scale: object, **server: object) -> str:
        return scenario_hash(
            _config(server={"fog_density_scale": scale, **server}), CLASS
        )

    assert scaled(0.01) != base
    assert scaled(0.01) != scaled(0.001)
    assert scaled(0.01) == scaled(1e-2, host="node7", world_reset="soft")
    assert scaled(1) == scaled(1.0)


def test_the_scenarios_class_is_part_of_it() -> None:
    assert scenario_hash(_config(), CLASS) != scenario_hash(_config(), "pkg.Other")


def test_the_order_the_config_holds_its_keys_in_does_not_matter() -> None:
    config = _config()
    reordered = {key: config[key] for key in reversed(config)}
    reordered["scenario"] = {"cut_in_distance_m": 12.0, "name": "cut_in"}
    assert scenario_hash(reordered, CLASS) == scenario_hash(config, CLASS)


def test_a_value_json_has_no_type_for_is_written_as_text() -> None:
    config = _config(scenario={"name": "cut_in", "route": Path("/routes/a.yaml")})
    assert scenario_hash(config, CLASS) == scenario_hash(
        _config(scenario={"name": "cut_in", "route": "/routes/a.yaml"}), CLASS
    )


@pytest.mark.parametrize(
    ("whole", "spelled"),
    [
        ({"timeout_seconds": 15}, {"timeout_seconds": 15.0}),
        ({"speeds": [10, 20]}, {"speeds": [10.0, 20.0]}),
        ({"nested": {"gap": {"m": 0}}}, {"nested": {"gap": {"m": -0.0}}}),
    ],
)
def test_equal_numbers_digest_alike(
    whole: dict[str, Any], spelled: dict[str, Any]
) -> None:
    """scenario.timeout_seconds=15 against the YAML's 15.0 is one scenario
    (#2481): a whole float is digested as the integer it equals, at any
    depth of a hashed section."""

    def scenario(**values: Any) -> str:
        return scenario_hash(_config(scenario={"name": "cut_in", **values}), CLASS)

    assert scenario(**whole) == scenario(**spelled)
    # A number that differs still differs, and a flag is not a number.
    assert scenario(timeout_seconds=15) != scenario(timeout_seconds=15.5)
    assert scenario(flag=True) != scenario(flag=1)
    assert scenario(flag=False) != scenario(flag=0.0)


def test_where_the_maps_files_sit_is_not_part_of_it() -> None:
    """The same map read from another directory -- an absolute path, another
    checkout, NISHISHINJUKU_XODR_PATH -- is one scenario (#2481); its name,
    source and pack still tell maps apart."""
    relative = _config(
        map={
            "name": "NishishinjukuMap",
            "xodr_path": "data/nishishinjuku_carla.xodr",
            "lanelet2_path": "data/nishishinjuku.osm",
            "overwrite_xodr": True,
        }
    )
    absolute = _config(
        map={
            "name": "NishishinjukuMap",
            "xodr_path": "/home/a/data/nishishinjuku_carla.xodr",
            "lanelet2_path": "/home/a/data/nishishinjuku.osm",
            "directory": "/home/a/maps",
            "overwrite_xodr": True,
        }
    )
    assert scenario_hash(absolute, CLASS) == scenario_hash(relative, CLASS)
    assert scenario_hash(absolute, CLASS) != scenario_hash(
        _config(map={**absolute["map"], "name": "Town01"}), CLASS
    )
    for key, value in (
        ("source", "git+https://example.com/maps@abc#Town10HD_Opt"),
        ("pack", "owner/repo/pack@1.0"),
        ("overwrite_xodr", False),
    ):
        assert scenario_hash(
            _config(map={**absolute["map"], key: value}), CLASS
        ) != scenario_hash(absolute, CLASS), key
    # Only the map's own paths: a path elsewhere is the scenario's.
    assert scenario_hash(
        _config(scenario={"name": "cut_in", "route_path": "a.yaml"}), CLASS
    ) != scenario_hash(
        _config(scenario={"name": "cut_in", "route_path": "b.yaml"}), CLASS
    )


def test_the_maps_sweep_only_lanelets_are_not_part_of_it() -> None:
    """``detect-no-3d-model`` adding or reordering an id in a map's config
    changes nothing a concrete case simulates: only a sweep's constraints
    read ``map.no_3d_model_lanelet_ids`` (#2676)."""
    base = _config(map={"name": "NishishinjukuMap"})
    for ids in ([], [3, 1, 2], [1, 2, 3, 4]):
        changed = _config(
            map={"name": "NishishinjukuMap", "no_3d_model_lanelet_ids": ids}
        )
        assert scenario_hash(changed, CLASS) == scenario_hash(base, CLASS), ids
    # Only the map's: the same key elsewhere is the scenario's.
    assert scenario_hash(
        _config(scenario={"name": "cut_in", "no_3d_model_lanelet_ids": [1]}), CLASS
    ) != scenario_hash(
        _config(scenario={"name": "cut_in", "no_3d_model_lanelet_ids": [2]}), CLASS
    )


def test_what_a_run_only_records_of_its_case_is_not_part_of_it() -> None:
    """How many cases a sweep expanded to, the case's tags and which of its
    parameters were drawn are logged and recorded, not simulated (#2951)."""
    route = {"match_index": 2, "case_count": 12, "drawn_params": []}
    scenario = {"name": "cut_in", "params": {"speed": 30}, "route": route}
    base = _config(scenario={**scenario, "case_tags": []})
    for changes in (
        {"route": {**route, "case_count": 18}},
        {"route": {**route, "drawn_params": ["speed"]}},
        {"route": {"match_index": 2}},
        {"case_tags": ["night"]},
    ):
        changed = _config(scenario={**scenario, "case_tags": [], **changes})
        assert scenario_hash(changed, CLASS) == scenario_hash(base, CLASS), changes
    # What the case runs still tells it apart.
    for changes in (
        {"route": {**route, "match_index": 3}},
        {"params": {"speed": 40}},
    ):
        changed = _config(scenario={**scenario, "case_tags": [], **changes})
        assert scenario_hash(changed, CLASS) != scenario_hash(base, CLASS), changes
    # Only the scenario's: a `case_count` elsewhere is what it is.
    assert scenario_hash(
        _config(ego={"spawn_lanelet_id": 242, "case_count": 1}), CLASS
    ) != scenario_hash(_config(ego={"spawn_lanelet_id": 242, "case_count": 2}), CLASS)


def test_the_scenarios_copy_of_the_maps_exclusion_list_is_not_part_of_it() -> None:
    """``scenario.route_exclude`` is ``${map.no_3d_model_lanelet_ids}`` again,
    which only an unexpanded route search reads (#3835): ``detect-no-3d-model``
    adding an id leaves an expanded case's hash as it was, as for the map's
    own list (#2676)."""
    scenario = {"name": "cut_in", "route": {"lanelet_ids": [101, 102]}}
    assert scenario_hash(
        _config(scenario={**scenario, "route_exclude": [3, 4]}), CLASS
    ) == scenario_hash(_config(scenario={**scenario, "route_exclude": []}), CLASS)
    assert scenario_hash(_config(scenario=scenario), CLASS) == scenario_hash(
        _config(scenario={**scenario, "route_exclude": [3]}), CLASS
    )


def test_where_the_traffic_backend_keeps_its_files_is_not_part_of_it() -> None:
    """A SLURM node with a network cache of its own, another SUMO executable
    or SUMO's floating car data recorded is one scenario (#2620); the
    network and the demand the options name still tell scenarios apart."""
    options = {"tm_port": 8100, "net_path": None, "route_path": None}
    base = _config(traffic={"backend": "sumo", "options": options})
    local = _config(
        traffic={
            "backend": "sumo",
            "options": {
                **options,
                "cache_dir": "/scratch/node7/sumo",
                "binary": "/opt/sumo/bin/sumo-gui",
                "fcd_output": True,
            },
        }
    )
    assert scenario_hash(local, CLASS) == scenario_hash(base, CLASS)
    for key in ("net_path", "route_path"):
        changed = _config(
            traffic={"backend": "sumo", "options": {**options, key: "a.xml"}}
        )
        assert scenario_hash(changed, CLASS) != scenario_hash(base, CLASS), key
    # Only the backend's options: a `binary` elsewhere is the scenario's.
    assert scenario_hash(
        _config(scenario={"name": "cut_in", "binary": "a"}), CLASS
    ) != scenario_hash(_config(scenario={"name": "cut_in", "binary": "b"}), CLASS)


def test_an_odd_path_counts_as_written() -> None:
    # Documented (module docstring, docs/wosac.md): the file is not read.
    assert scenario_hash(_config(odd="odd.yaml"), CLASS) != scenario_hash(
        _config(odd="/home/a/odd.yaml"), CLASS
    )


class _Scenario(BaseScenario):
    def setup(self) -> None: ...

    def is_done(self) -> bool:
        return True


def test_build_scenario_gives_the_scenario_the_hash_of_its_config() -> None:
    from autoware_carla_scenario.examples.run import _set_scenario_hash

    cfg = OmegaConf.create(_config(seed=3))
    scenario = _Scenario(
        EgoConfig(
            spawn_location=SpawnTransform(
                carla.Transform(carla.Location(x=0, y=0, z=0))
            ),
            vehicle_type="vehicle.mini.cooper",
        )
    )
    assert scenario.scenario_hash is None
    _set_scenario_hash(cfg, scenario)
    assert scenario.scenario_hash == scenario_hash(
        _config(seed=3), f"{__name__}._Scenario"
    )


def test_build_scenario_hashes_the_fog_density_scale() -> None:
    from autoware_carla_scenario.examples.run import _set_scenario_hash

    def built(scale: object) -> str | None:
        server = {"host": "localhost", "port": 2000, "fog_density_scale": scale}
        scenario = _Scenario(
            EgoConfig(
                spawn_location=SpawnTransform(
                    carla.Transform(carla.Location(x=0, y=0, z=0))
                ),
                vehicle_type="vehicle.mini.cooper",
            )
        )
        _set_scenario_hash(OmegaConf.create(_config(server=server)), scenario)
        return scenario.scenario_hash

    name = f"{__name__}._Scenario"
    assert built(0.01) == scenario_hash(
        _config(server={"fog_density_scale": 0.01}), name
    )
    assert built(None) == scenario_hash(_config(), name)
    assert built(0.01) != built(None)


def test_a_file_name_that_is_not_utf_8_hashes_as_its_bytes() -> None:
    """argv's non-UTF-8 bytes reach the config as lone surrogates
    (``os.fsdecode``): hashed as those bytes, not a UnicodeEncodeError
    (#3218), and apart from another name's."""
    import os

    def odd(name: bytes) -> str:
        return scenario_hash(_config(odd=os.fsdecode(name)), CLASS)

    assert odd(b"/data/odd_caf\xe9.yaml") == odd(b"/data/odd_caf\xe9.yaml")
    assert odd(b"/data/odd_caf\xe9.yaml") != odd(b"/data/odd_caf\xe8.yaml")
    assert odd("/data/odd_café.yaml".encode()) == scenario_hash(
        _config(odd="/data/odd_café.yaml"), CLASS
    )


_COMMIT = "0" * 40


def _map_source(source: Any) -> str:
    return scenario_hash(
        {"seed": 0, "map": {"name": "T", "source": source}, "scenario": {"a": 1}},
        CLASS,
    )


def test_a_token_in_the_maps_source_is_not_part_of_it() -> None:
    """A token in the source's URL names no revision: runs reaching one
    repository with two tokens are one scenario, as the map cache has them
    as one repository (url_cache_key, #2541; #4050)."""
    from autoware_carla_scenario.maps.source import url_cache_key

    a = f"https://oauth2:TOKEN_A@gitlab.example.com/o/r@{_COMMIT}#maps/T"
    b = a.replace("TOKEN_A", "TOKEN_B")
    assert _map_source(a) == _map_source(b)
    assert _map_source("https://TOKEN_A@github.com/o/r@main#T") == _map_source(
        "https://TOKEN_B@github.com/o/r@main#T"
    )
    assert _map_source("https://TOKEN_A@github.com/o/r@main#T") == _map_source(
        "https://github.com/o/r@main#T"
    )
    # The repository, ref and path are still the scenario.
    assert _map_source(a) != _map_source(a.replace("/o/r@", "/o/s@"))
    assert _map_source(a) != _map_source(a.replace(_COMMIT, "1" * 40))
    assert _map_source(a) != _map_source(a.replace("#maps/T", "#maps/U"))
    # One hash where the cache has one repository, two where it has two: an
    # ssh user name is no secret, and is kept.
    sources = (
        a,
        b,
        "https://oauth2@gitlab.example.com/o/r#T",
        "https://gitlab.example.com/o/r#T",
        "https://TOKEN_A@github.com/o/r@main#T",
        "https://github.com/o/r@main#T",
        "ssh://git@github.com/o/r@v1#T",
        "ssh://git:pw@github.com/o/r@v1#T",
        "ssh://deploy@github.com/o/r@v1#T",
        "ssh://github.com/o/r@v1#T",
        "git@github.com:o/r@v1#T",
    )
    for first in sources:
        for second in sources:
            assert (_map_source(first) == _map_source(second)) == (
                url_cache_key(first) == url_cache_key(second)
            ), (first, second)
    assert _map_source("ssh://git:pw@github.com/o/r@v1#T") == _map_source(
        "ssh://git@github.com/o/r@v1#T"
    )
    assert _map_source("ssh://git@github.com/o/r@v1#T") != _map_source(
        "ssh://github.com/o/r@v1#T"
    )
    assert _map_source("ssh://git@github.com/o/r@v1#T") != _map_source(
        "ssh://deploy@github.com/o/r@v1#T"
    )


@pytest.mark.parametrize(
    ("map_section", "digest"),
    [
        # Digests as computed before #4050: a config without credentials
        # in its map's source keeps the hash its runs were given.
        (..., "8d15d265e80e2ea90e122f4f53e87312803208204a30ea2fb57c7d9a46c6f67b"),
        (None, "22e70a1bd5605fb0f66791c58bd9f85d8f277047575648abcbef1122b9dac278"),
        (
            {"name": "T"},
            "c3eaafbcb7d66b2007d1a8515d88b9db2e837f4f24a585797ddad07f62fa52f7",
        ),
        (
            {"name": "T", "source": None},
            "dcbb05a522644e2223f68e8bf5d61d8ee4abb9c97222231c53ef0a91cbc62816",
        ),
        (
            {"name": "T", "source": 7},
            "79e5f19b14567aa61b4b18ef0dbf17f4c0ada0fc7f18cb07e0f8153674045bc2",
        ),
        (
            {
                "name": "T",
                "source": f"git+https://huggingface.co/datasets/o/n@{_COMMIT}#maps/T",
            },
            "9a2b904b07d0fee6e706b1478a802fe73cf2e9fbaab87808c27bba18cf2bf3bf",
        ),
        (
            {"name": "T", "source": "https://github.com/o/r@main#maps/T"},
            "f95eeda9b01628327fba1d5b3c63841de637d0a0c2afcdde27e94c0d3c62689e",
        ),
        (
            {"name": "T", "source": "ssh://git@github.com/o/r@v1#T"},
            "399fa79091ed1b1b58fe4975862fe38100e875e676612ba72f449b54b00ed4f9",
        ),
        (
            {"name": "T", "source": "git@github.com:o/r@v1#T"},
            "326def1184ae01471d6e7c3f8311c15f312df510059792c887428730cabd5dd2",
        ),
        (
            {"name": "T", "source": "/home/a/maps@x/repo#T"},
            "554b8d6d1faaf46b55f8b23cac3d2e23de2cc34b93a26ff942edb62340036171",
        ),
        (
            {"name": "T", "source": "file:///srv/maps/repo@abc#T"},
            "4a53a82863d2ea49c386c51a50d2d4ce15a54fa8e407c916be4d33be69dac793",
        ),
        (
            {
                "name": "T",
                "source": "https://huggingface.co/datasets/o/n/tree/main/maps/T",
            },
            "22d25ac287e373783fe53fdc983eafc52a7f61c5e7d2d8db9beaa9fe19decde9",
        ),
        (
            {
                "name": "T",
                "source": f"https://gitlab.example.com/o/r@{_COMMIT}#maps/T",
            },
            "f3cb12bb1e77c7caf1a1ced0c1ca505faeb0100f7e6c0a71823f7e3ddde13df5",
        ),
    ],
)
def test_a_maps_source_without_credentials_hashes_as_it_did(
    map_section: Any, digest: str
) -> None:
    config: dict[str, Any] = {
        "seed": 0,
        "scenario": {"name": "cut_in", "cut_in_distance_m": 12.0},
        "ego": {"spawn_lanelet_id": 242},
    }
    if map_section is not ...:
        config["map"] = map_section
    assert scenario_hash(config, CLASS) == digest
