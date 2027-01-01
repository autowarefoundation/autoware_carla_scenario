"""The OpenDRIVE map of a map that has only a Lanelet2 one (maps/derived_opendrive.py)."""

from __future__ import annotations

import logging
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Iterator

import pytest

from autoware_carla_scenario.maps.cache import CACHE_ROOT_ENV

roadgen = pytest.importorskip("roadgen")

import lanelet2  # noqa: E402
import typesafe_carla.carla as carla  # noqa: E402

from autoware_carla_scenario.coordinate.map_manager import MapManager  # noqa: E402
from autoware_carla_scenario.maps import resolve_map_paths  # noqa: E402
from autoware_carla_scenario.maps.derived_opendrive import (  # noqa: E402
    derived_opendrive_dir,
    opendrive_from_lanelet2,
)

_NISHISHINJUKU = Path(__file__).parents[3] / "data" / "nishishinjuku.osm"


@pytest.fixture(autouse=True)
def _own_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv(CACHE_ROOT_ENV, str(tmp_path / "maps"))
    MapManager.reset()
    yield
    MapManager.reset()


@pytest.fixture
def local_map(tmp_path: Path) -> Path:
    """A ``Local`` map at latitude 0, as CARLA's towns are: a two-lane road
    climbing from (100, 50) to (200, 90), on both sides of the equator."""
    m = roadgen.Map()
    for y in (50.0, -150.0):
        m.add_road(
            start=(100.0, y, 1.0),
            end=(200.0, y + 40.0, 5.0),
            lanes=[
                roadgen.Lane(width=3.5, direction="forward"),
                roadgen.Lane(width=3.5, direction="backward"),
            ],
        )
    directory = tmp_path / "town"
    directory.mkdir()
    path = directory / "lanelet2_map.osm"
    m.export_lanelet2(str(path), trace=False)
    (directory / "map_projector_info.yaml").write_text("projector_type: Local\n")
    return path


def _misses(xodr: Path, osm: Path, spacing: float = 5.0) -> list[float]:
    """How far the OpenDRIVE's lane centre is from points of every road
    lanelet's centreline, placed as a run places them: metres, sorted."""
    manager = MapManager.get_instance()
    manager.initialize(xodr_path=xodr, lanelet2_path=osm)
    world = carla.Map("map", xodr.read_text(encoding="utf-8"))
    dx, dy = manager.mgrs_offset
    misses = []
    for lanelet in manager.lanelet_map.laneletLayer:
        if lanelet.attributes["subtype"] != "road":
            continue
        line = list(lanelet.centerline)
        for a, b in zip(line, line[1:]):
            if math.hypot(b.x - a.x, b.y - a.y) < 1e-6:
                continue
            x, y = (a.x + b.x) / 2 - dx, (a.y + b.y) / 2 - dy
            # At the road's height: the nearest lane is looked for in 3D.
            z = (a.z + b.z) / 2 - manager.z_offset
            waypoint = world.get_waypoint(carla.Location(x, -y, z))
            assert waypoint is not None
            at = waypoint.transform.location
            misses.append(math.hypot(at.x - x, at.y + y))
    assert misses
    return sorted(misses)


def test_a_local_map_at_the_equator_is_converted_in_its_own_frame(
    local_map: Path,
) -> None:
    with pytest.raises(ValueError, match="equator"):  # why it is moved first
        roadgen.read_lanelet2(str(local_map))
    xodr = opendrive_from_lanelet2(local_map, "Town")
    assert derived_opendrive_dir() in xodr.parents
    assert xodr.name == "Town.xodr"
    assert _misses(xodr, local_map)[-1] < 0.02
    assert MapManager.get_instance().mgrs_offset == pytest.approx((0.0, 0.0), abs=1e-3)
    header = ET.parse(xodr).getroot().find("header")
    assert header is not None
    assert float(header.attrib["west"]) == pytest.approx(100.0, abs=5.0)
    assert float(header.attrib["south"]) == pytest.approx(-150.0, abs=5.0)


@pytest.mark.parametrize(
    ("projector_type", "projector"),
    [
        ("LocalCartesian", "LocalCartesianProjector"),
        ("TransverseMercator", "TransverseMercatorProjector"),
    ],
)
def test_a_map_in_a_tangent_plane_is_converted_in_that_plane(
    local_map: Path, projector_type: str, projector: str
) -> None:
    from autoware_carla_scenario.coordinate.projection import (
        PROJECTOR_BY_AUTOWARE_TYPE,
        make_projector,
    )

    # Off its zone's meridian, where UTM's north is not the plane's.
    origin = lanelet2.io.Origin(35.68, 139.69, 40.0)
    plane = make_projector(PROJECTOR_BY_AUTOWARE_TYPE[projector_type], origin)
    tree = ET.parse(local_map)
    for node in tree.getroot().iter("node"):
        tags = {tag.get("k"): tag for tag in node.findall("tag")}
        x, y = (float(tags[k].get("v") or "") for k in ("local_x", "local_y"))
        gps = plane.reverse(lanelet2.core.BasicPoint3d(x, y, 0.0))
        node.set("lat", repr(gps.lat))
        node.set("lon", repr(gps.lon))
        for key in ("local_x", "local_y"):
            node.remove(tags[key])
    tree.write(local_map)
    (local_map.parent / "map_projector_info.yaml").write_text(
        f"projector_type: {projector_type}\n"
        "map_origin: {latitude: 35.68, longitude: 139.69, altitude: 40.0}\n"
    )
    xodr = opendrive_from_lanelet2(local_map)
    assert _misses(xodr, local_map)[-1] < 0.02


def test_a_tangent_plane_needs_its_origin(local_map: Path) -> None:
    (local_map.parent / "map_projector_info.yaml").write_text(
        "projector_type: LocalCartesian\n"
    )
    with pytest.raises(ValueError, match="needs the map_origin"):
        opendrive_from_lanelet2(local_map)


def test_an_mgrs_map_lines_up_by_its_georeference() -> None:
    xodr = opendrive_from_lanelet2(_NISHISHINJUKU, "NishishinjukuMap")
    misses = _misses(xodr, _NISHISHINJUKU)
    # Lanes are fitted, and a few ends squared off: not exact, but no offset.
    assert misses[len(misses) // 2] < 0.05
    assert misses[int(len(misses) * 0.95)] < 0.3


def test_a_map_is_converted_once(
    local_map: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = opendrive_from_lanelet2(local_map, "Town")
    with monkeypatch.context() as patched:
        patched.setitem(sys.modules, "roadgen", None)  # importing it now fails
        assert opendrive_from_lanelet2(local_map, "Town") == first
    # Read another way, or edited, it is another map.
    (local_map.parent / "map_projector_info.yaml").write_text(
        "projector_type: Local\nmap_origin: {latitude: 1.0, longitude: 2.0}\n"
    )
    assert opendrive_from_lanelet2(local_map, "Town") != first


def test_without_roadgen_the_error_names_the_map(
    local_map: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "roadgen", None)
    with pytest.raises(ImportError, match=r"lanelet2_map\.osm.*map\.xodr_path"):
        opendrive_from_lanelet2(local_map)


def test_a_map_that_cannot_be_converted_is_named(local_map: Path) -> None:
    local_map.write_text("<osm version='0.6'><node id='7' lat='0' lon='0'/></osm>")
    with pytest.raises(ValueError, match=r"lanelet2_map\.osm.*node 7.*local_x"):
        opendrive_from_lanelet2(local_map)
    local_map.write_text("<osm version='0.6'></osm>")
    with pytest.raises(ValueError, match=r"roadgen cannot convert .*lanelet2_map"):
        opendrive_from_lanelet2(local_map)


def test_what_the_conversion_leaves_out_is_said(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING):
        opendrive_from_lanelet2(_NISHISHINJUKU)
    assert "crosswalk" in caplog.text


# -- map.generate_xodr -------------------------------------------------------


def test_generate_xodr_is_off_by_default(local_map: Path) -> None:
    paths = resolve_map_paths({"directory": str(local_map.parent)})
    assert paths.xodr_path is None
    assert not derived_opendrive_dir().exists()


def test_generate_xodr_gives_the_run_an_opendrive_to_drive_on(local_map: Path) -> None:
    paths = resolve_map_paths(
        {"directory": str(local_map.parent), "generate_xodr": True}
    )
    assert paths.xodr_path == opendrive_from_lanelet2(local_map, "town")
    # Served to mini-carla as an xodr_path is, and not captured over.
    assert paths.install_xodr == paths.xodr_path
    assert paths.opendrive_path is None


def test_generate_xodr_reads_the_map_as_the_run_does(local_map: Path) -> None:
    (local_map.parent / "map_projector_info.yaml").unlink()
    paths = resolve_map_paths(
        {
            "lanelet2_path": str(local_map),
            "name": "Town",
            "projector_type": "local_xy",
            "generate_xodr": "true",
        }
    )
    assert paths.xodr_path == opendrive_from_lanelet2(local_map, "Town", "local_xy")


def test_an_opendrive_the_map_has_is_kept(local_map: Path) -> None:
    config = {"directory": str(local_map.parent), "generate_xodr": True}
    assert resolve_map_paths({**config, "xodr_path": "given.xodr"}).xodr_path == Path(
        "given.xodr"
    )
    shipped = local_map.parent / "town.xodr"
    shipped.write_text("<OpenDRIVE/>")
    assert resolve_map_paths(config).xodr_path == shipped


def test_an_opendrive_taken_from_carla_is_not(local_map: Path) -> None:
    config = {"directory": str(local_map.parent)}
    captured = resolve_map_paths(config).opendrive_path
    assert captured is not None
    captured.parent.mkdir(parents=True, exist_ok=True)
    captured.write_text("<OpenDRIVE/>")
    assert resolve_map_paths(config).xodr_path == captured
    generated = resolve_map_paths({**config, "generate_xodr": True})
    assert generated.xodr_path != captured and not generated.xodr_is_derived


def test_generate_xodr_needs_a_lanelet2_map() -> None:
    config = {"name": "Town", "generate_xodr": True}
    with pytest.raises(ValueError, match=r"map\.generate_xodr.*map\.lanelet2_path"):
        resolve_map_paths(config)
    # A source not fetched yet is no error.
    assert resolve_map_paths(config, allow_fetch=False).xodr_path is None


def test_generate_xodr_is_a_switch(local_map: Path) -> None:
    with pytest.raises(ValueError, match=r"map\.generate_xodr"):
        resolve_map_paths({"lanelet2_path": str(local_map), "generate_xodr": "maybe"})
