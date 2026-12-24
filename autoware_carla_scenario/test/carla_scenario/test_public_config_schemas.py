"""The public config classes hold the shipped YAMLs and the docs' defaults (#1289).

``docs/tutorial.md`` tells a scenario package to reuse the public config
classes as its structured schema, yet ``MapConfig`` refused
``map/nishishinjuku.yaml``'s ``overwrite_xodr`` and the ``no_3d_model_lanelet_ids``
every map sets, and ``DriverConfig`` refused ``driver/default.yaml``'s
``bridge`` and ``t4_scene*`` keys.  Every block of a shipped config that a
public class describes must merge into it, the default groups must set the
class's defaults and declare every field (else Hydra's struct mode refuses
``<group>.<field>=...``, #3337) -- in their nested blocks too
(``driver.control``, ``driver.lateral``, ``ros2.control``,
``autoware.launcher`` and each ``traffic/<group>.yaml``'s ``options``,
#3371) -- and the docs' parameter tables must name fields with their
defaults.
"""

from __future__ import annotations

import dataclasses
import re
import types
import typing
from pathlib import Path
from typing import Any, Optional

import pytest
import yaml
from omegaconf import OmegaConf

from autoware_carla_scenario import (
    AutowareBridgeConfig,
    DriverConfig,
    EgoVehicleConfig,
    EntityConfig,
    MapConfig,
    ServerConfig,
    TrafficManagerBackendConfig,
)
from autoware_carla_scenario.autoware_stack import DockerAutowareConfig
from autoware_carla_scenario.driver.base import DriverClientConfig
from autoware_carla_scenario.entity.hils_entity import HilsEgoConfig
from autoware_carla_scenario.ros2.config import Ros2EgoConfig
from autoware_carla_scenario.scenario_config import DriverControlSpec
from autoware_carla_scenario.traffic.sumo.config import SumoBackendConfig
from autoware_carla_scenario.traffic.sumo.hybrid import HybridBackendConfig

_PACKAGE = Path(__file__).resolve().parents[2]
_CONF = _PACKAGE / "src" / "autoware_carla_scenario" / "examples" / "conf"
_DOCS = _PACKAGE / "docs"

#: The public class each top-level config key is read with.
_SCHEMAS: dict[str, type] = {
    "server": ServerConfig,
    "map": MapConfig,
    "ego": EgoVehicleConfig,
    "entity": EntityConfig,
    "driver": DriverConfig,
    "traffic_manager": TrafficManagerBackendConfig,
    "autoware": AutowareBridgeConfig,
    "hils": HilsEgoConfig,
    "ros2": Ros2EgoConfig,
}

#: Keys of a block that are not fields of its class: sub-blocks read on their
#: own, which the class's reader ignores too (``autoware.launcher`` builds the
#: launcher, ``ros2.control`` the controller).
_SUB_BLOCKS: dict[str, set[str]] = {
    "autoware": {"launcher"},
    "ros2": {"control"},
}

#: Fields the default groups leave out on purpose: deprecated ones, which a
#: config should not set (``autoware.timeout_s`` never had an effect).
_DEPRECATED: dict[str, set[str]] = {
    "autoware": {"timeout_s"},
}

#: The shipped files whose blocks are the defaults of their classes.
_DEFAULT_FILES = {
    "config.yaml",
    "driver/default.yaml",
    "ego/default.yaml",
    "entity/default.yaml",
    "server/localhost.yaml",
    "traffic_manager/default.yaml",
    "hils/default.yaml",
    "ros2/default.yaml",
}

#: The docs whose parameter tables document these keys.
_DOCUMENTED = ("usage.md", "t4_scene.md", "t4_dataset.md")


def _shipped_blocks() -> list[tuple[str, str, dict[str, Any]]]:
    """(file relative to conf/, key, block) for every block a class describes."""
    out: list[tuple[str, str, dict[str, Any]]] = []
    for path in sorted(_CONF.rglob("*.yaml")):
        document = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        for key, block in document.items():
            if key in _SCHEMAS and isinstance(block, dict):
                ignored = _SUB_BLOCKS.get(key, set())
                block = {k: v for k, v in block.items() if k not in ignored}
                out.append((path.relative_to(_CONF).as_posix(), key, block))
    return out


_BLOCKS = _shipped_blocks()


def _documented() -> list[tuple[str, str, str, Any]]:
    """(doc, group, key, default) for every row of the docs' tables."""
    row = re.compile(
        r"^\| `(" + "|".join(_SCHEMAS) + r")\.(\w+)` \| (?:[^|\\]|\\\|)+ \| "
        r"(`[^`]*`|\*\*required\*\*) \|",
        flags=re.MULTILINE,
    )
    out: list[tuple[str, str, str, Any]] = []
    for doc in _DOCUMENTED:
        for group, key, cell in row.findall((_DOCS / doc).read_text("utf-8")):
            value = "???" if cell == "**required**" else yaml.safe_load(cell[1:-1])
            out.append((doc, group, key, value))
    return out


_ROWS = _documented()


def test_every_group_with_a_public_class_is_covered() -> None:
    assert {key for _, key, _ in _BLOCKS} == set(_SCHEMAS)
    assert {"map/nishishinjuku.yaml", "map/town10hd_opt.yaml"} <= {
        name for name, key, _ in _BLOCKS if key == "map"
    }
    assert _DEFAULT_FILES <= {name for name, _, _ in _BLOCKS}


@pytest.mark.parametrize(
    ("name", "key", "block"),
    _BLOCKS,
    ids=[f"{name}:{key}" for name, key, _ in _BLOCKS],
)
def test_the_shipped_block_merges_into_its_public_class(
    name: str, key: str, block: dict[str, Any]
) -> None:
    schema = OmegaConf.structured(_SCHEMAS[key])
    merged = OmegaConf.merge(schema, block)
    if name in _DEFAULT_FILES:
        assert OmegaConf.to_container(merged) == OmegaConf.to_container(
            schema
        ), f"{name} sets a {key} value other than {_SCHEMAS[key].__name__}'s default"


def _nested_dataclass(hint: Any) -> Optional[type]:
    """The dataclass the type *hint* names, ``Optional[...]`` unwrapped, or
    None for any other type."""
    if typing.get_origin(hint) in (typing.Union, types.UnionType):
        args = [arg for arg in typing.get_args(hint) if arg is not type(None)]
        if len(args) == 1:
            hint = args[0]
    if isinstance(hint, type) and dataclasses.is_dataclass(hint):
        return hint
    return None


def _undeclared(cls: type, block: dict[str, Any], prefix: str = "") -> set[str]:
    """The fields of *cls* that *block* does not declare, as dotted paths
    below it: a field whose type is a dataclass (``Optional`` or not) and
    whose value is a mapping is followed into, so ``control.kp`` is missing
    from a ``driver`` block whose ``control`` leaves ``kp`` out."""
    hints = typing.get_type_hints(cls)
    missing: set[str] = set()
    for field in dataclasses.fields(cls):
        if not field.init:
            continue
        if field.name not in block:
            missing.add(prefix + field.name)
            continue
        nested = _nested_dataclass(hints[field.name])
        value = block[field.name]
        if nested is not None and isinstance(value, dict):
            missing |= _undeclared(nested, value, f"{prefix}{field.name}.")
    return missing


def _default_document(key: str) -> dict[str, Any]:
    """The *key* block of the default files that set it, merged, as written
    (its sub-blocks too)."""
    blocks = [
        document[key]
        for name in sorted(_DEFAULT_FILES)
        for document in [yaml.safe_load((_CONF / name).read_text("utf-8")) or {}]
        if isinstance(document.get(key), dict)
    ]
    assert blocks, f"no default file sets {key}"
    merged = OmegaConf.to_container(OmegaConf.merge(*blocks))
    assert isinstance(merged, dict)
    return {str(k): v for k, v in merged.items()}


@pytest.mark.parametrize("key", sorted(_SCHEMAS))
def test_the_default_groups_declare_every_field(key: str) -> None:
    # Hydra's struct mode refuses an override of a key the composed config
    # does not have, so a field the default groups leave out cannot be set
    # with `<key>.<field>=...` though the class takes it (#3337) -- nor one
    # of a nested block, `driver.control.<field>=...` (#3371).
    block = {
        k: v
        for k, v in _default_document(key).items()
        if k not in _SUB_BLOCKS.get(key, set())
    }
    undeclared = _undeclared(_SCHEMAS[key], block)
    deprecated = _DEPRECATED.get(key, set())
    assert deprecated <= undeclared
    missing = undeclared - deprecated
    assert not missing, (
        f"the default config declares no {key}.{', '.join(sorted(missing))}: "
        f"add {_SCHEMAS[key].__name__}'s default to the shipped YAML"
    )


#: The sub-blocks of :data:`_SUB_BLOCKS`, each with the class whose fields it
#: takes and the keys besides those its reader takes (the launcher's type, and
#: the ``command`` launcher's command line).
_SUB_BLOCK_SCHEMAS: dict[tuple[str, str], tuple[type, set[str]]] = {
    ("ros2", "control"): (DriverControlSpec, set()),
    ("autoware", "launcher"): (DockerAutowareConfig, {"type", "command"}),
}


def test_every_sub_block_is_covered() -> None:
    assert set(_SUB_BLOCK_SCHEMAS) == {
        (key, sub) for key, subs in _SUB_BLOCKS.items() for sub in subs
    }


@pytest.mark.parametrize(
    ("key", "sub"),
    sorted(_SUB_BLOCK_SCHEMAS),
    ids=[f"{key}.{sub}" for key, sub in sorted(_SUB_BLOCK_SCHEMAS)],
)
def test_the_default_sub_blocks_declare_every_field(key: str, sub: str) -> None:
    # `ros2.control.wheelbase_m=3.0` and `autoware.launcher.docker=podman`
    # were refused: the blocks left those keys out (#3371).
    cls, extra = _SUB_BLOCK_SCHEMAS[(key, sub)]
    block = _default_document(key)[sub]
    assert isinstance(block, dict)
    missing = _undeclared(cls, block) | (extra - set(block))
    assert not missing, (
        f"the default config declares no {key}.{sub}."
        f"{', '.join(sorted(missing))}: add {cls.__name__}'s default to the "
        "shipped YAML"
    )


def test_ros2_control_holds_the_driver_control_defaults() -> None:
    # The same gains as driver.control, each at its default.
    schema = OmegaConf.structured(DriverControlSpec)
    block = _default_document("ros2")["control"]
    assert OmegaConf.to_container(OmegaConf.merge(schema, block)) == (
        OmegaConf.to_container(schema)
    )
    assert block == _default_document("driver")["control"]


#: The options class of each shipped ``traffic`` group's backend; ``None``
#: for a backend that takes no options.
_TRAFFIC_OPTIONS: dict[str, Optional[type]] = {
    "traffic_manager": TrafficManagerBackendConfig,
    "sumo": SumoBackendConfig,
    "hybrid": HybridBackendConfig,
    "none": None,
}

#: Options a ``traffic`` group leaves out on purpose.  The ``sumo`` demand's
#: rates and spans: ``traffic.options`` is digested into the scenario hash
#: (``scenario_hash.py``), so declaring them, even at their defaults, would
#: change the hash of every ``traffic=sumo`` run; they are set with a leading
#: ``+``.  The ``hybrid`` backend's ``mesoscopic.scenario_vehicles``, which
#: it refuses.
_TRAFFIC_UNDECLARED: dict[str, set[str]] = {
    "sumo": {
        "ambient.period_s",
        "ambient.end_s",
        "ambient.fringe_factor",
        "ambient.use_safe_weights",
        "pedestrians.period_s",
        "pedestrians.end_s",
        "bicycles.period_s",
        "bicycles.end_s",
    },
    "hybrid": {"mesoscopic.scenario_vehicles"},
}


def test_every_traffic_group_is_covered() -> None:
    groups = {path.stem for path in (_CONF / "traffic").glob("*.yaml")}
    assert groups == set(_TRAFFIC_OPTIONS)


@pytest.mark.parametrize("group", sorted(_TRAFFIC_OPTIONS))
def test_the_traffic_groups_declare_every_option(group: str) -> None:
    # `traffic=sumo traffic.options.cache_dir=...` was refused: the group
    # left the option out (#3371).
    document = yaml.safe_load((_CONF / "traffic" / f"{group}.yaml").read_text())
    traffic = document["traffic"]
    assert traffic["backend"] == group
    options = traffic["options"]
    cls = _TRAFFIC_OPTIONS[group]
    if cls is None:
        assert options == {}
        return
    undeclared = _undeclared(cls, options)
    exempt = _TRAFFIC_UNDECLARED.get(group, set())
    assert exempt <= undeclared, f"traffic/{group}.yaml declares {exempt - undeclared}"
    missing = undeclared - exempt
    assert not missing, (
        f"traffic/{group}.yaml declares no traffic.options."
        f"{', '.join(sorted(missing))}: add {cls.__name__}'s default"
    )


def test_the_docs_tables_are_parsed() -> None:
    documented = {(group, key) for _, group, key, _ in _ROWS}
    assert {
        ("map", "name"),
        ("map", "projector_type"),
        ("map", "overwrite_xodr"),
        ("map", "no_3d_model_lanelet_ids"),
        ("driver", "t4_scene_map"),
    } <= documented


@pytest.mark.parametrize(
    ("doc", "group", "key", "value"),
    _ROWS,
    ids=[f"{doc}:{group}.{key}" for doc, group, key, _ in _ROWS],
)
def test_the_docs_tables_document_the_defaults(
    doc: str, group: str, key: str, value: Any
) -> None:
    defaults = OmegaConf.to_container(OmegaConf.structured(_SCHEMAS[group]))
    assert isinstance(defaults, dict)
    assert key in defaults, f"docs/{doc} documents {group}.{key}, no field"
    assert defaults[key] == value, f"docs/{doc}: {group}.{key}"


def test_every_map_field_is_documented() -> None:
    documented = {key for _, group, key, _ in _ROWS if group == "map"}
    assert documented == {f.name for f in dataclasses.fields(MapConfig)}


def _defaults(cls: type) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for f in dataclasses.fields(cls):
        if f.default_factory is not dataclasses.MISSING:
            out[f.name] = f.default_factory()
        else:
            out[f.name] = f.default
    return out


def test_the_driver_schema_has_the_runtime_driver_fields() -> None:
    # DriverClientConfig is what the run builds from the `driver` block; the
    # controller (`control`, `lateral`) and the bridge (`bridge`) are read on
    # their own.
    schema = _defaults(DriverConfig)
    runtime = _defaults(DriverClientConfig)
    # The runner injects the server clock. A second driver setting could disagree.
    assert "simulation_timestep_s" not in schema
    assert (
        runtime.pop("simulation_timestep_s")
        == _defaults(ServerConfig)["fixed_delta_seconds"]
    )
    assert set(schema) - {"control", "bridge", "lateral"} == set(runtime)
    for key, value in runtime.items():
        if key in ("cameras", "lidars", "actor_sensors"):
            continue  # Specs here, DriverCameraConfig / ... there.
        if isinstance(value, tuple):
            value = list(value)
        assert schema[key] == value, f"driver.{key}"


def test_the_driver_schema_takes_a_bridge_mapping() -> None:
    # driver/default.yaml's comment: a mapping takes AutowareBridgeConfig's fields.
    bridge = {"address": "0.0.0.0:50052", "ready_timeout_ticks": 1200}
    merged = OmegaConf.merge(OmegaConf.structured(DriverConfig), {"bridge": bridge})
    assert OmegaConf.to_container(merged.bridge) == bridge
    assert OmegaConf.structured(DriverConfig).bridge is None
