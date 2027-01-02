"""The scenario_simulator_v2 importer (:mod:`autoware_carla_scenario.ssv2`):
what each part of a scenario becomes, on the Nishishinjuku map.

The behaviour of the documents it writes against scenario_simulator_v2's own
runs is :mod:`test_ssv2_parity`'s.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator

import pytest
import yaml

from autoware_carla_scenario.authoring.persistence import dump_document_yaml
from autoware_carla_scenario.maps.pack_reference import pack_map_name
from autoware_carla_scenario.authoring.validator import validate_document
from autoware_carla_scenario.ssv2 import (
    Conversion,
    MapFiles,
    Packages,
    convert,
    convert_text,
    read_text,
)

_TEST = Path(__file__).resolve().parents[1]
_REPO = _TEST.parents[1]
_DATA = _REPO / "data"
FIXTURES = _TEST / "data" / "ssv2" / "fixtures"
PARITY = _TEST / "data" / "ssv2" / "parity" / "scenarios"

NISHISHINJUKU = MapFiles(
    group="nishishinjuku",
    name="NishishinjukuMap",
    lanelet2=str(_DATA / "nishishinjuku.osm"),
    xodr=str(_DATA / "nishishinjuku_carla.xodr"),
)


def _one(path: Path, **kwargs: Any) -> Conversion:
    conversions = convert(path, map_files=NISHISHINJUKU, **kwargs)
    assert len(conversions) == 1
    return conversions[0]


def _errors(c: Conversion) -> list[str]:
    return [str(d) for d in c.diagnostics if d.severity == "error"]


def _walk(node: Any) -> Iterator[Any]:
    yield node
    for child in node.children:
        yield from _walk(child)


def _conditions(c: Conversion) -> Iterator[Any]:
    doc = c.document
    roots = [a.trigger for a in doc.actions if a.trigger is not None]
    roots += list(doc.assertions.pass_conditions) + list(doc.assertions.fail_conditions)
    for root in roots:
        yield from _walk(root)


def _action(c: Conversion, action_id: str) -> Any:
    return next(a for a in c.document.actions if a.id == action_id)


@pytest.mark.parametrize("path", sorted(PARITY.glob("*.yaml")), ids=lambda p: p.stem)
def test_each_parity_scenario_converts_whole_into_a_valid_document(path: Path) -> None:
    c = _one(path)
    assert _errors(c) == []
    assert validate_document(c.document).errors == ()
    assert len(c.document.assertions.pass_conditions) == 1


@pytest.mark.parametrize("path", sorted(PARITY.glob("*.yaml")), ids=lambda p: p.stem)
def test_a_conversion_is_the_same_every_time(path: Path) -> None:
    first = dump_document_yaml(_one(path).document)
    assert dump_document_yaml(_one(path).document) == first


def test_the_ego_is_spawned_where_the_scenario_teleports_it_at_its_speed() -> None:
    doc = _one(PARITY / "cut_in.yaml").document
    ego = doc.ego
    assert ego is not None
    assert ego.spawn.lanelet_id == 183
    # ssv2 places its rear axle at s 10; its box centre is 1.4 m ahead.
    assert float(ego.spawn.s.value) == pytest.approx(11.4)
    assert ego.initial_speed_kmh == pytest.approx(8 * 3.6)
    # Its BoundingBox and Axles: what the preview's STL driver needs.
    vehicle = ego.specified_vehicle
    assert vehicle is not None
    assert vehicle.wheelbase_m == pytest.approx(2.8)
    assert vehicle.minimum_turning_radius_m is not None


def test_a_lane_change_is_one_by_its_target_lane_over_its_distance() -> None:
    c = _one(PARITY / "cut_in.yaml")
    change = next(a for a in c.document.actions if a.type == "lane_change")
    assert change.actor == "npc"
    assert change.params["direction"] == "left"
    # Crossing from halfway along ssv2's 20 m, where ssv2 crosses the line.
    assert change.params["start_after_m"] == pytest.approx(10.0)
    assert "lane_change_length_m" not in change.params
    # ssv2 has no overriding: a new lateral or speed command takes over.
    assert change.overrides is True


def test_the_scenario_s_variations_become_the_document_s_sweep() -> None:
    c = _one(PARITY / "cut_in_sweep.yaml")
    sweep = c.document.sweep
    assert sweep is not None
    values = {name: rule[0]["values"] for name, rule in sweep.constraints.items()}
    assert values == {"npc_speed": [11.0, 14.0], "cut_at": [40.0, 55.0]}
    names = {p.name for p in c.document.parameters}
    assert {"npc_speed", "cut_at"} <= names


def test_expanding_the_variations_gives_one_document_per_case_in_ssv2_s_order() -> None:
    conversions = convert(
        PARITY / "cut_in_sweep.yaml", map_files=NISHISHINJUKU, expand=True
    )
    assert [c.document.id for c in conversions] == [
        f"cut_in_sweep_{i}" for i in range(4)
    ]
    assert [c.case for c in conversions] == [
        {"NPC_SPEED": "11", "CUT_AT": "40"},
        {"NPC_SPEED": "11", "CUT_AT": "55"},
        {"NPC_SPEED": "14", "CUT_AT": "40"},
        {"NPC_SPEED": "14", "CUT_AT": "55"},
    ]


def test_numeric_parameters_and_expressions_stay_parameters() -> None:
    doc = _one(PARITY / "parameters.yaml").document
    names = {p.name for p in doc.parameters}
    assert {"ego_s", "gap", "ego_speed", "brake_gap"} <= names
    ego = doc.ego
    assert ego is not None
    assert "${" in str(ego.spawn.s.value)


def test_a_speed_action_is_complete_when_its_actor_reaches_its_target() -> None:
    """ssv2 has no overriding: a SpeedAction a later one takes over from
    stays running until its actor reaches its target, which the framework's
    action, stopped by the newer one, would not."""
    c = _one(PARITY / "speed_chain.yaml")
    slow_down = _action(c, "npc_slow_down")
    sticky = [n for n in _walk(slow_down.trigger) if n.type == "sticky"]
    bands = [
        n
        for s in sticky
        for n in _walk(s)
        if n.type == "speed" and n.params.get("entity") == "npc"
    ]
    assert sorted(n.params["rule"] for n in bands) == [
        "greater_than_or_equal",
        "less_than_or_equal",
    ]
    low, high = sorted(float(n.params["value"]) for n in bands)
    assert low < 14.0 < high


def test_every_negation_is_a_logical_one() -> None:
    """The framework's ``not`` flips a verdict; ssv2's is a logical NOT."""
    for path in sorted(PARITY.glob("*.yaml")):
        for node in _conditions(_one(path)):
            if node.type == "not":
                assert node.params.get("holds_when_pending") is True, path.name


def test_the_document_keeps_vehicles_in_their_lane_and_lights_unlit() -> None:
    c = _one(PARITY / "stop_behind.yaml")
    own_lane = _action(c, "ssv2_own_lane")
    assert own_lane.type == "traffic_parameters"
    assert own_lane.params == {"lane_changes": False}
    signals = _action(c, "ssv2_unlit_signals")
    assert signals.type == "traffic_signal"
    assert signals.phase == "init"


@pytest.mark.parametrize(
    ("scenario", "kind"),
    [("stop_behind", "vehicle"), ("pedestrian_walk", "pedestrian")],
)
def test_each_road_user_kind_gets_the_bounds_the_preview_driver_needs(
    scenario: str, kind: str
) -> None:
    doc = _one(PARITY / f"{scenario}.yaml").document
    params = {p.name: p for p in doc.parameters}
    assert f"{kind}_lateral_speed_max_mps" in params
    assert f"{kind}_decel_max_mps2" in params
    if kind == "vehicle":
        # The vehicles' Performance.maxDeceleration.
        assert params["vehicle_decel_max_mps2"].default == pytest.approx(6.0)


def test_a_reserved_id_gets_a_suffix() -> None:
    c = _one(PARITY / "cut_in.yaml")
    assert c.document.id == "cut_in_ssv2"


def test_the_yaml_and_its_xml_convert_alike() -> None:
    from_yaml = convert(
        FIXTURES / "RoutingAction.FollowTrajectoryAction-straight.yaml",
        map_files=MapFiles(),
    )
    from_xml = convert(
        FIXTURES / "RoutingAction.FollowTrajectoryAction-straight.xosc",
        map_files=MapFiles(),
    )
    strip = lambda c: dump_document_yaml(c.document).replace(".xosc", ".yaml")  # noqa: E731
    assert [strip(c) for c in from_xml] == [strip(c) for c in from_yaml]


def test_text_converts_as_its_file_does() -> None:
    path = PARITY / "stop_behind.yaml"
    from_text = convert_text(path.read_text(), path.name, map_files=NISHISHINJUKU)
    assert dump_document_yaml(from_text[0].document) == dump_document_yaml(
        _one(path).document
    )


def test_a_catalog_reference_is_read_from_the_package_it_names() -> None:
    packages = Packages(
        {
            "openscenario_experimental_catalog": FIXTURES
            / "packages"
            / "openscenario_experimental_catalog"
        }
    )
    source = read_text(
        (FIXTURES / "sample.yaml").read_text(),
        "sample.yaml",
        path=FIXTURES / "sample.yaml",
    )
    assert source.root is not None
    conversions = convert(FIXTURES / "sample.yaml", packages=packages)
    assert conversions
    assert not any("not found" in d.message for c in conversions for d in c.diagnostics)


@pytest.mark.parametrize(
    "path",
    sorted(p for p in FIXTURES.iterdir() if p.suffix in (".yaml", ".xosc")),
    ids=lambda p: p.name,
)
def test_every_fixture_converts_or_says_why_not(path: Path) -> None:
    conversions = convert(path, packages=Packages({}))
    assert conversions
    for c in conversions:
        # Whatever it left out it says, at a place in the scenario.
        assert all(d.path for d in c.diagnostics)


def test_the_command_writes_the_document(tmp_path: Path) -> None:
    from autoware_carla_scenario.authoring.document_cli import main

    out = tmp_path / "doc.yaml"
    status = main(
        [
            "import-ssv2",
            str(PARITY / "stop_behind.yaml"),
            "--map-group",
            "nishishinjuku",
            "--lanelet2",
            str(_DATA / "nishishinjuku.osm"),
            "--xodr",
            str(_DATA / "nishishinjuku_carla.xodr"),
            "-q",
            "-o",
            str(out),
        ]
    )
    assert status == 0
    written = yaml.safe_load(out.read_text())
    assert written["id"] == "stop_behind"


def test_the_command_writes_one_file_a_case_into_a_directory(tmp_path: Path) -> None:
    from autoware_carla_scenario.authoring.document_cli import main

    status = main(
        [
            "import-ssv2",
            str(PARITY / "cut_in_sweep.yaml"),
            "--map-group",
            "nishishinjuku",
            "--lanelet2",
            str(_DATA / "nishishinjuku.osm"),
            "--expand",
            "-q",
            "-o",
            str(tmp_path),
        ]
    )
    assert status == 0
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        f"cut_in_sweep_{i}.yaml" for i in range(4)
    ]


def _first_parity() -> Path:
    return sorted(PARITY.glob("*"))[0]


def test_a_map_of_no_group_names_no_group() -> None:
    """A map given by its files alone is run from its directory, through a
    group of its own: the document names no built-in group for it, which
    would read as the map being that group's."""
    lanelet2 = str(_DATA / "nishishinjuku.osm")
    files = MapFiles(lanelet2=lanelet2, xodr=NISHISHINJUKU.xodr)
    (c,) = convert(_first_parity(), map_files=files)
    assert c.document.map.group == ""
    assert c.document.map.directory == str(Path(lanelet2).parent)


def _autoware_folder(folder: Path) -> str:
    """An Autoware map folder at *folder* holding the Nishishinjuku map."""
    folder.mkdir(parents=True)
    (folder / "lanelet2_map.osm").symlink_to(_DATA / "nishishinjuku.osm")
    return str(folder / "lanelet2_map.osm")


def _name_warnings(c: Conversion) -> list[str]:
    return [
        d.message
        for d in c.diagnostics
        if d.severity == "warning" and "map.name" in d.message
    ]


def test_a_map_in_a_content_pack_is_named_by_the_pack(tmp_path: Path) -> None:
    """A content pack's Autoware map folder is named ``autoware``: the
    document's map.name is the CARLA world the pack's ``carla-pack.json``
    says the folder is of, not the folder's name."""
    pack = tmp_path / "SamplePack"
    lanelet2 = _autoware_folder(pack / "Content" / "HDMaps" / "SampleTwin" / "autoware")
    (pack / "carla-pack.json").write_text(
        json.dumps(
            {
                "name": "SamplePack",
                "maps": [
                    {"name": "OtherTwin", "package": "/SamplePack/Maps/OtherTwin"},
                    {"name": "SampleTwin", "package": "/SamplePack/Maps/SampleTwin"},
                ],
                "files": [
                    "Content/HDMaps/OtherTwin/autoware/lanelet2_map.osm",
                    "Content/HDMaps/SampleTwin/autoware/lanelet2_map.osm",
                ],
            }
        )
    )
    files = MapFiles(lanelet2=lanelet2, xodr=NISHISHINJUKU.xodr)
    (c,) = convert(_first_parity(), map_files=files)
    assert c.document.map.name == "SampleTwin"
    assert c.document.map.directory == str(Path(lanelet2).parent)
    assert _name_warnings(c) == []
    # map.directory given without a name is named by its pack too.
    given = MapFiles(
        lanelet2=lanelet2,
        xodr=NISHISHINJUKU.xodr,
        directory=str(Path(lanelet2).parent),
    )
    (c,) = convert(_first_parity(), map_files=given)
    assert c.document.map.name == "SampleTwin"


def test_a_pack_of_one_map_names_it(tmp_path: Path) -> None:
    pack = tmp_path / "SamplePack"
    lanelet2 = _autoware_folder(pack / "maps" / "autoware")
    (pack / "carla-pack.json").write_text(
        json.dumps({"maps": [{"name": "SampleTwin"}]})
    )
    files = MapFiles(lanelet2=lanelet2, xodr=NISHISHINJUKU.xodr)
    (c,) = convert(_first_parity(), map_files=files)
    assert c.document.map.name == "SampleTwin"


def test_a_map_folder_the_pack_does_not_list_is_named_by_it_with_a_warning(
    tmp_path: Path,
) -> None:
    """A ``Content/HDMaps/<map>`` the manifest does not list is not given
    the pack's only map: the folder name stays, with the warning."""
    pack = tmp_path / "SamplePack"
    lanelet2 = _autoware_folder(pack / "Content" / "HDMaps" / "Renamed" / "autoware")
    (pack / "carla-pack.json").write_text(
        json.dumps({"maps": [{"name": "SampleTwin"}]})
    )
    files = MapFiles(lanelet2=lanelet2, xodr=NISHISHINJUKU.xodr)
    (c,) = convert(_first_parity(), map_files=files)
    assert c.document.map.name == "autoware"
    assert _name_warnings(c)


@pytest.mark.parametrize("maps", [1, True, "SampleTwin", {"name": "SampleTwin"}])
def test_a_manifest_with_no_list_of_maps_names_nothing(
    tmp_path: Path, maps: object
) -> None:
    pack = tmp_path / "SamplePack"
    folder = pack / "maps" / "autoware"
    folder.mkdir(parents=True)
    (pack / "carla-pack.json").write_text(json.dumps({"maps": maps}))
    assert pack_map_name(folder) is None


def test_a_map_name_that_is_not_text_is_not_a_name(tmp_path: Path) -> None:
    pack = tmp_path / "SamplePack"
    folder = pack / "maps" / "autoware"
    folder.mkdir(parents=True)
    (pack / "carla-pack.json").write_text(json.dumps({"maps": [{"name": 5}]}))
    assert pack_map_name(folder) is None


def test_a_map_folder_in_no_pack_is_named_by_it_with_a_warning(
    tmp_path: Path,
) -> None:
    """Outside a content pack the folder's name is all there is: it is
    map.name, with a warning to set it to the CARLA world."""
    lanelet2 = _autoware_folder(tmp_path / "autoware")
    files = MapFiles(lanelet2=lanelet2, xodr=NISHISHINJUKU.xodr)
    (c,) = convert(_first_parity(), map_files=files)
    assert c.document.map.name == "autoware"
    (warning,) = _name_warnings(c)
    assert "'autoware'" in warning
    assert "CARLA world" in warning
    # A name given is kept, and nothing is said.
    named = MapFiles(lanelet2=lanelet2, xodr=NISHISHINJUKU.xodr, name="SampleTwin")
    (c,) = convert(_first_parity(), map_files=named)
    assert c.document.map.name == "SampleTwin"
    assert _name_warnings(c) == []


def test_a_map_of_a_group_keeps_it() -> None:
    (c,) = convert(_first_parity(), map_files=NISHISHINJUKU)
    assert c.document.map.group == "nishishinjuku"


def _npc_size(text: str) -> tuple[Any, list[str]]:
    path = PARITY / "stop_behind.yaml"
    (c,) = convert_text(text, path.name, map_files=NISHISHINJUKU)
    npc = next(e for e in c.document.entities if e.id == "npc")
    warnings = [d.message for d in c.diagnostics if d.severity == "warning"]
    return npc, warnings


def _npc_dimensions(text: str, old: str, new: str) -> str:
    """*text* with *old* replaced by *new* in the npc's part alone."""
    head, npc = text.split("    - name: npc", 1)
    assert old in npc
    return head + "    - name: npc" + npc.replace(old, new, 1)


def test_a_vehicle_s_size_is_its_length_width_and_height() -> None:
    """A 5.3 x 2.0 x 2.3 m van is to be a van, not a car of its footprint:
    ``vehicle_type: auto`` is given the height as well."""
    van = _npc_dimensions(
        (PARITY / "stop_behind.yaml").read_text(),
        "            width: 1.8\n            length: 4.5\n            height: 1.5\n",
        "            width: 2.0\n            length: 5.3\n            height: 2.3\n",
    )
    npc, warnings = _npc_size(van)
    assert npc.vehicle_type == "auto"
    assert npc.size is not None
    assert (npc.size.length, npc.size.width, npc.size.height) == (5.3, 2.0, 2.3)
    assert not any("height" in w for w in warnings)


@pytest.mark.parametrize(
    ("height", "reason"),
    [
        ("", "a value is missing"),
        ("            height: 0\n", "not a positive size"),
        ("            height: $undeclared\n", "not declared"),
    ],
    ids=["missing", "zero", "undeclared"],
)
def test_a_height_that_cannot_be_read_leaves_the_length_and_width(
    height: str, reason: str
) -> None:
    vehicle, warnings = _npc_size(
        _npc_dimensions(
            (PARITY / "stop_behind.yaml").read_text(),
            "            height: 1.5\n",
            height,
        )
    )
    assert vehicle.vehicle_type == "auto"
    assert vehicle.size is not None
    assert (vehicle.size.length, vehicle.size.width) == (4.5, 1.8)
    assert vehicle.size.height is None
    assert any(
        "its height is left out of its size" in w and reason in w for w in warnings
    )
