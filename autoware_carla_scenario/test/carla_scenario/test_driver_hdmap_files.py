"""driver.hdmap_files: a map set's file names and map ids (#1728).

Needs no roadgen, unlike ``test_driver_hdmap.py``: these are what
``driver.hdmap_export`` re-exports from the checked module.
"""

from __future__ import annotations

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
