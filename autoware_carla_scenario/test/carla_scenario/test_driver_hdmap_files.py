"""driver.hdmap_files: a map set's file names and map ids (#1728).

Needs no roadgen, unlike ``test_driver_hdmap.py``: these are what
``driver.hdmap_export`` re-exports from the checked module.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Mapping, Optional

import pytest

from autoware_carla_scenario.driver import hdmap_export, hdmap_files
from autoware_carla_scenario.driver.hdmap_files import map_id_for


@pytest.mark.parametrize(
    ("map_name", "opendrive", "provided", "expected"),
    [
        ("Carla/Maps/Town 10", "<OpenDRIVE/>", None, "Town_10-255e3acfbbbf"),
        ("Carla/Maps/Town 10", "<OpenDRIVE/>", {}, "Town_10-255e3acfbbbf"),
        (
            "Carla/Maps/Town 10",
            "<OpenDRIVE/>",
            {"t4": b"\x01" * 32, "lanelet2": bytes(range(32))},
            "Town_10-7f78b558602e",
        ),
        ("", "x", {}, "map-2d711642b726"),
    ],
)
def test_map_id_is_pinned(
    map_name: str,
    opendrive: str,
    provided: Optional[Mapping[str, bytes]],
    expected: str,
) -> None:
    """Map ids name sets already on disk: moving the function changes none."""
    assert map_id_for(map_name, opendrive, provided) == expected


def test_hdmap_export_re_exports_the_same_objects() -> None:
    for name in hdmap_files.__all__:
        assert getattr(hdmap_export, name) is getattr(hdmap_files, name), name
    assert hdmap_export.__all__ == [
        "MANIFEST_FILE",
        "MAP_FORMATS",
        "default_map_dir",
        "export_map",
        "map_id_for",
    ]


_OSM = (
    "<?xml version='1.0'?>\n<osm version='0.6'><node id='1' lat='0' lon='0'/></osm>\n"
)


@pytest.fixture
def given_osm(tmp_path: Path) -> Path:
    path = tmp_path / "given" / "lanelet2_map.osm"
    path.parent.mkdir()
    path.write_text(_OSM, encoding="utf-8")
    return path


def test_a_given_map_without_projector_keeps_its_id(
    given_osm: Path, tmp_path: Path
) -> None:
    """Sets already on disk: a given map without a projector keeps its id."""
    map_id = hdmap_export.export_map(
        "<OpenDRIVE/>", "Town", tmp_path / "maps", formats=(), lanelet2_path=given_osm
    )
    assert map_id == "Town-c1e43f649d0f"


def test_the_projector_of_a_given_map_is_in_its_id(
    given_osm: Path, tmp_path: Path
) -> None:
    """#2378: editing only the projector used to reuse the stale set."""
    maps = tmp_path / "maps"
    projector = given_osm.parent / "map_projector_info.yaml"
    ids = []
    for grid in ("54SUE", "53SQU"):
        text = f"projector_type: MGRS\nvertical_datum: WGS84\nmgrs_grid: {grid}\n"
        projector.write_text(text, encoding="utf-8")
        map_id = hdmap_export.export_map(
            "<OpenDRIVE/>", "Town", maps, formats=(), lanelet2_path=given_osm
        )
        assert (maps / map_id / "map_projector_info.yaml").read_text() == text
        ids.append(map_id)
    assert ids[0] != ids[1]
    assert "Town-c1e43f649d0f" not in ids


@pytest.mark.parametrize(
    ("set_version", "installed", "expected"),
    [("0.45.0", "0.45.0", False), ("0.44.0", "0.45.0", True), ("", "0.45.0", True)],
)
def test_formats_another_roadgen_converted_are_converted_again(
    set_version: str, installed: str, expected: bool
) -> None:
    """#2446: the id digests the inputs only; the roadgen is checked apart."""
    assert hdmap_files.converted_by_another_roadgen(set_version, installed) is expected


_MAP_FRAME_OSM = (
    "<?xml version='1.0'?>\n<osm version='0.6'>"
    "<node id='1' lat='35.6' lon='139.7'>"
    '<tag k="local_x" v="89338.2831"/><tag k="local_y" v="43125.8105"/>'
    '<tag k="ele" v="6.706"/></node>'
    "<node id='2' lat='35.6' lon='139.7'>"
    "<tag k='local_x' v='92008.5'/><tag k='local_y' v='45335.1'/>"
    "<tag k='type' v='begin'/></node></osm>\n"
)


def test_a_given_map_in_the_map_frame_is_moved_into_the_local_frame(
    tmp_path: Path,
) -> None:
    """A content pack's map is the run's MGRS offset away from ``local``:
    with that offset the set's copy is in ``local`` (lat/lon kept), the
    manifest says by how much, and the offset is in the id."""
    given = tmp_path / "given" / "lanelet2_map.osm"
    given.parent.mkdir()
    given.write_text(_MAP_FRAME_OSM, encoding="utf-8")
    maps = tmp_path / "maps"
    plain = hdmap_export.export_map(
        "<OpenDRIVE/>", "Town", maps, formats=(), lanelet2_path=given
    )
    moved = hdmap_export.export_map(
        "<OpenDRIVE/>",
        "Town",
        maps,
        formats=(),
        lanelet2_path=given,
        local_offset=(92008.5, 45335.1, -0.054),
    )
    assert moved != plain
    assert (maps / plain / "lanelet2_map.osm").read_text() == _MAP_FRAME_OSM
    text = (maps / moved / "lanelet2_map.osm").read_text()
    assert '<tag k="local_x" v="-2670.2169"/>' in text
    assert '<tag k="local_y" v="-2209.2895"/>' in text
    assert '<tag k="ele" v="6.7600"/>' in text
    assert "<tag k='local_x' v='0.0000'/><tag k='local_y' v='0.0000'/>" in text
    assert "lat='35.6' lon='139.7'" in text and "<tag k='type' v='begin'/>" in text
    entry = hdmap_files.read_manifest(maps / moved)["formats"]["lanelet2"]
    assert entry["local_offset"] == [92008.5, 45335.1, -0.054]
    assert entry["provided"] is True


def test_a_zero_offset_copies_the_given_map_as_it_is(
    given_osm: Path, tmp_path: Path
) -> None:
    """A map in ``local`` already (offset zero) keeps the set it had."""
    map_id = hdmap_export.export_map(
        "<OpenDRIVE/>",
        "Town",
        tmp_path / "maps",
        formats=(),
        lanelet2_path=given_osm,
        local_offset=(0.0, 0.0, 0.0),
    )
    assert map_id == "Town-c1e43f649d0f"


@pytest.mark.parametrize("offset", [(1.0, 2.0), (float("nan"), 0.0, 0.0)])
def test_a_malformed_offset_is_refused(
    given_osm: Path, tmp_path: Path, offset: tuple
) -> None:
    with pytest.raises(ValueError, match="local_offset"):
        hdmap_export.export_map(
            "<OpenDRIVE/>",
            "Town",
            tmp_path / "maps",
            formats=(),
            lanelet2_path=given_osm,
            local_offset=offset,  # type: ignore[arg-type]
        )


def test_local_z_is_moved_with_ele(tmp_path: Path) -> None:
    """#4431: ``local_z``, which a ``Local`` map is read from, moves too."""
    given = tmp_path / "given" / "lanelet2_map.osm"
    given.parent.mkdir()
    given.write_text(
        "<osm><node id='1' lat='0' lon='0'>"
        '<tag k="local_x" v="10"/><tag k="local_y" v="20"/>'
        '<tag k="ele" v="3"/><tag k="local_z" v="4"/></node></osm>\n',
        encoding="utf-8",
    )
    maps = tmp_path / "maps"
    map_id = hdmap_export.export_map(
        "<OpenDRIVE/>",
        "Town",
        maps,
        formats=(),
        lanelet2_path=given,
        local_offset=(1.0, 2.0, 0.5),
    )
    text = (maps / map_id / "lanelet2_map.osm").read_text()
    assert '<tag k="ele" v="2.5000"/><tag k="local_z" v="3.5000"/>' in text
    assert '<tag k="local_x" v="9.0000"/><tag k="local_y" v="18.0000"/>' in text


#: Node 1 has lat/lon alone; node 2 MGRS tags the run did not read it from
#: (LocalCartesianUTM); node 3 is self-closing, node 4 has a local_z, and
#: node 5 is not among the points the run loaded.
_READ_ELSEWHERE_OSM = (
    "<?xml version='1.0'?>\n<osm version='0.6'>\n"
    '  <node id="1" lat="35.6" lon="139.7">\n'
    '    <tag k="ele" v="34.137"/>\n'
    '    <tag k="type" v="stop"/>\n'
    "  </node>\n"
    '  <node id="2" lat="35.6" lon="139.7">\n'
    '    <tag k="mgrs_code" v="54SUE815501"/>\n'
    '    <tag k="local_x" v="81596.1357"/>\n'
    '    <tag k="local_y" v="50194.0803"/>\n'
    '    <tag k="ele" v="34.137"/>\n'
    "  </node>\n"
    "  <node id='3' lat='35.6' lon='139.7' />\n"
    '  <node id="4" lat="35.6" lon="139.7">'
    '<tag k="local_x" v="7"/><tag k="local_y" v="8"/><tag k="local_z" v="9"/>'
    "</node>\n"
    '  <node id="5" lat="35.6" lon="139.7">\n'
    '    <tag k="local_x" v="11"/>\n'
    "  </node>\n"
    "</osm>\n"
)

_POINTS = {
    1: (-59.5943, 56.6501, -8.4846),
    2: (-1.25, 2.5, 0.75),
    3: (3.0, -4.0, 5.0),
    4: (6.0, 7.0, 8.0),
}


def test_every_node_is_written_where_the_run_read_it(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """#4431: with the run's points, each node of the copy carries local_x /
    local_y / ele at its point -- added where it had none, set where its tags
    held another frame's -- lat/lon and its other tags kept; a node the run
    did not load is moved by the offset alone, with a warning."""
    given = tmp_path / "given" / "lanelet2_map.osm"
    given.parent.mkdir()
    given.write_text(_READ_ELSEWHERE_OSM, encoding="utf-8")
    maps = tmp_path / "maps"
    offset = (0.0, 0.0, 42.62)
    shifted = hdmap_export.export_map(
        "<OpenDRIVE/>",
        "Town",
        maps,
        formats=(),
        lanelet2_path=given,
        local_offset=offset,
    )
    with caplog.at_level("WARNING", logger=hdmap_export.__name__):
        placed = hdmap_export.export_map(
            "<OpenDRIVE/>",
            "Town",
            maps,
            formats=(),
            lanelet2_path=given,
            local_offset=offset,
            local_points=_POINTS,
        )
    # Not the set that only moved it: one a version before wrote is not reused.
    assert placed != shifted
    assert "1 node(s)" in caplog.text
    text = (maps / placed / "lanelet2_map.osm").read_text()
    assert (
        '  <node id="1" lat="35.6" lon="139.7">\n'
        '    <tag k="ele" v="-8.4846"/>\n'
        '    <tag k="type" v="stop"/>\n'
        '    <tag k="local_x" v="-59.5943"/>\n'
        '    <tag k="local_y" v="56.6501"/>\n'
        "  </node>\n"
    ) in text
    assert (
        '    <tag k="mgrs_code" v="54SUE815501"/>\n'
        '    <tag k="local_x" v="-1.2500"/>\n'
        '    <tag k="local_y" v="2.5000"/>\n'
        '    <tag k="ele" v="0.7500"/>\n'
    ) in text
    assert (
        "<node id='3' lat='35.6' lon='139.7'>"
        '<tag k="local_x" v="3.0000"/><tag k="local_y" v="-4.0000"/>'
        '<tag k="ele" v="5.0000"/></node>'
    ) in text
    assert (
        '<tag k="local_x" v="6.0000"/><tag k="local_y" v="7.0000"/>'
        '<tag k="local_z" v="8.0000"/><tag k="ele" v="8.0000"/></node>'
    ) in text
    # Not loaded: moved by the offset alone, nothing added.
    assert (
        '<node id="5" lat="35.6" lon="139.7">\n    <tag k="local_x" v="11.0000"/>\n  </node>'
        in text
    )
    entry = hdmap_files.read_manifest(maps / placed)["formats"]["lanelet2"]
    assert entry["local_offset"] == [0.0, 0.0, 42.62]


def test_points_where_the_offset_moves_the_tags_keep_the_copy_and_id(
    tmp_path: Path,
) -> None:
    """A map read from its tags (MGRS with local tags) is the copy it was,
    in the set it was: the points change nothing the offset did not."""
    given = tmp_path / "given" / "lanelet2_map.osm"
    given.parent.mkdir()
    osm = _MAP_FRAME_OSM.replace(
        "<tag k='type' v='begin'/>", "<tag k='ele' v='0.5'/><tag k='type' v='begin'/>"
    )
    given.write_text(osm, encoding="utf-8")
    maps = tmp_path / "maps"
    offset = (92008.5, 45335.1, -0.054)
    shifted = hdmap_export.export_map(
        "<OpenDRIVE/>",
        "Town",
        maps,
        formats=(),
        lanelet2_path=given,
        local_offset=offset,
    )
    before = (maps / shifted / "lanelet2_map.osm").read_text()
    shutil.rmtree(maps)
    # Where the MGRS projector reads them: within a micrometre of the tags.
    points = {
        1: (89338.2831 - 92008.5 + 1e-6, 43125.8105 - 45335.1, 6.706 + 0.054),
        2: (0.0, -1e-6, 0.554),
    }
    placed = hdmap_export.export_map(
        "<OpenDRIVE/>",
        "Town",
        maps,
        formats=(),
        lanelet2_path=given,
        local_offset=offset,
        local_points=points,
    )
    assert placed == shifted
    assert (maps / placed / "lanelet2_map.osm").read_text() == before


def test_points_with_no_offset_place_only_what_needs_it(
    given_osm: Path, tmp_path: Path
) -> None:
    """No offset and every node where its tags are: copied as it is; points
    alone, without the run's offset (another file), change nothing."""
    maps = tmp_path / "maps"
    as_is = hdmap_export.export_map(
        "<OpenDRIVE/>",
        "Town",
        maps,
        formats=(),
        lanelet2_path=given_osm,
        local_points={1: (1.0, 2.0, 3.0)},
    )
    assert as_is == "Town-c1e43f649d0f"
    placed = hdmap_export.export_map(
        "<OpenDRIVE/>",
        "Town",
        maps,
        formats=(),
        lanelet2_path=given_osm,
        local_offset=(0.0, 0.0, 0.0),
        local_points={1: (1.0, 2.0, 3.0)},
    )
    assert placed != as_is
    text = (maps / placed / "lanelet2_map.osm").read_text()
    assert (
        "<node id='1' lat='0' lon='0'><tag k=\"local_x\" v=\"1.0000\"/>"
        '<tag k="local_y" v="2.0000"/><tag k="ele" v="3.0000"/></node>'
    ) in text
