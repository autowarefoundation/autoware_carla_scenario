"""The driver's map set's Lanelet2 map (``_driver_lanelet2_path``) and the
offset it is moved into the ``local`` frame by: only the run's own map is in
the map frame (``_given_map_offset``), its nodes where the run read them
(``_own_map_points``)."""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from autoware_carla_scenario.coordinate import map_manager
from autoware_carla_scenario.entity.carla_driver_entity import (
    _driver_lanelet2_path,
    _given_map_offset,
    _own_map_points,
)


@pytest.fixture
def own_map(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "pack" / "lanelet2_map.osm"
    path.parent.mkdir()
    path.write_text("<osm/>", encoding="utf-8")
    manager = SimpleNamespace(
        lanelet2_path=path, mgrs_offset=(92008.5, 45335.1), z_offset=-0.054
    )
    monkeypatch.setattr(map_manager.MapManager, "get_instance", lambda: manager)
    return path


def test_the_runs_own_map_is_moved_by_its_offset(own_map: Path) -> None:
    assert _given_map_offset(str(own_map)) == (92008.5, 45335.1, -0.054)


def test_a_link_to_the_runs_own_map_is_moved_too(own_map: Path, tmp_path: Path) -> None:
    link = tmp_path / "link.osm"
    link.symlink_to(own_map)
    assert _given_map_offset(str(link)) == (92008.5, 45335.1, -0.054)


def test_another_file_is_copied_as_it_is(own_map: Path, tmp_path: Path) -> None:
    other = tmp_path / "other.osm"
    other.write_text("<osm/>", encoding="utf-8")
    assert _given_map_offset(str(other)) is None
    assert _given_map_offset(None) is None


def test_no_map_loaded_moves_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    class Unloaded:
        @property
        def lanelet2_path(self) -> Path:
            raise RuntimeError("MapManager is not initialized")

    monkeypatch.setattr(map_manager.MapManager, "get_instance", lambda: Unloaded())
    assert _given_map_offset("/maps/lanelet2_map.osm") is None


def test_the_set_holds_the_runs_own_map_by_default(
    own_map: Path, tmp_path: Path
) -> None:
    """So the policy reads the map the scenario runs on, moved into local."""
    assert _driver_lanelet2_path(None) == str(own_map)
    assert _given_map_offset(_driver_lanelet2_path(None)) == (92008.5, 45335.1, -0.054)


def test_a_given_map_still_wins(own_map: Path, tmp_path: Path) -> None:
    other = tmp_path / "other.osm"
    other.write_text("<osm/>", encoding="utf-8")
    assert _driver_lanelet2_path(str(other)) == str(other)


def test_without_a_lanelet2_map_of_its_own_the_set_is_converted(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class Unloaded:
        @property
        def lanelet2_path(self) -> Path:
            raise RuntimeError("MapManager is not initialized")

    monkeypatch.setattr(map_manager.MapManager, "get_instance", lambda: Unloaded())
    assert _driver_lanelet2_path(None) is None
    gone = SimpleNamespace(lanelet2_path=tmp_path / "missing.osm")
    monkeypatch.setattr(map_manager.MapManager, "get_instance", lambda: gone)
    assert _driver_lanelet2_path(None) is None


def test_the_points_are_where_the_run_read_its_map_in_local(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The ``MapManager``'s points less its offset, by node id (#4431)."""
    points = [
        SimpleNamespace(id=4, x=81596.0, y=50194.0, z=34.137),
        SimpleNamespace(id=15, x=81590.0, y=50191.0, z=34.0),
    ]
    manager = SimpleNamespace(
        mgrs_offset=(81655.5, 50137.5),
        z_offset=42.5,
        lanelet_map=SimpleNamespace(pointLayer=points),
    )
    monkeypatch.setattr(map_manager.MapManager, "get_instance", lambda: manager)
    got = _own_map_points()
    assert got is not None
    assert got.keys() == {4, 15}
    assert got[4] == pytest.approx((-59.5, 56.5, -8.363))
    assert got[15] == pytest.approx((-65.5, 53.5, -8.5))


def test_no_map_loaded_has_no_points(monkeypatch: pytest.MonkeyPatch) -> None:
    class Unloaded:
        @property
        def mgrs_offset(self) -> tuple:
            raise RuntimeError("MapManager is not initialized")

    monkeypatch.setattr(map_manager.MapManager, "get_instance", lambda: Unloaded())
    assert _own_map_points() is None


_DATA = Path(__file__).resolve().parents[3] / "data"

#: Node 4 of nishishinjuku as the run reads it, in ``local``: CARLA's
#: (x, -y, z), whatever the map's projector and tags (#4431).
_NODE_4 = (-59.594, 56.650, -8.485)

_TAG = re.compile(r'<tag k="(local_x|local_y|ele)" v="([^"]*)"/>')
_NODE = re.compile(r'<node id="(\d+)"[^>]*>(.*?)</node>', re.DOTALL)


def _nishishinjuku(directory: Path, case: str) -> Path:
    """nishishinjuku as it is (``mgrs``), with lat/lon alone, or under a
    LocalCartesianUTM descriptor with its MGRS tags kept."""
    text = (_DATA / "nishishinjuku.osm").read_text(encoding="utf-8")
    if case == "lat_lon_only":
        text = re.sub(r'\s*<tag k="(local_x|local_y|mgrs_code)" v="[^"]*"/>', "", text)
    directory.mkdir()
    path = directory / "lanelet2_map.osm"
    path.write_text(text, encoding="utf-8")
    if case == "local_cartesian_utm":
        (directory / "map_projector_info.yaml").write_text(
            "projector_type: LocalCartesianUTM\nvertical_datum: WGS84\n"
            "map_origin:\n  latitude: 35.68396\n  longitude: 139.69033\n"
            "  altitude: 0.0\n",
            encoding="utf-8",
        )
    return path


@pytest.mark.parametrize("case", ["mgrs", "lat_lon_only", "local_cartesian_utm"])
def test_the_runs_own_map_is_written_where_the_run_read_it(
    case: str, tmp_path: Path
) -> None:
    """#4431: every node of the set's copy is where the run read it, in
    ``local`` -- a map with lat/lon alone has its local tags added, MGRS tags
    under another projector are replaced -- and an MGRS map read from lat/lon
    within a millimetre of its tags is the copy, in the set, it was."""
    pytest.importorskip("lanelet2")
    from autoware_carla_scenario.coordinate.map_manager import MapManager
    from autoware_carla_scenario.driver.hdmap_export import MAP_FORMATS, export_map

    own = _nishishinjuku(tmp_path / "pack", case)
    xodr = _DATA / "nishishinjuku_carla.xodr"
    MapManager.reset()
    mm = MapManager.get_instance()
    mm.initialize(xodr, own)
    try:
        offset = _given_map_offset(str(own))
        assert offset is not None
        points = _own_map_points()
        assert points is not None
        opendrive = xodr.read_text(encoding="utf-8")
        map_id = export_map(
            opendrive,
            "NishishinjukuMap",
            tmp_path / "maps",
            ("lanelet2",),
            lanelet2_path=own,
            local_offset=offset,
            local_points=points,
        )
        shifted = export_map(
            opendrive,
            "NishishinjukuMap",
            tmp_path / "shifted",
            ("lanelet2",),
            lanelet2_path=own,
            local_offset=offset,
        )
    finally:
        MapManager.reset()
    text = (tmp_path / "maps" / map_id / MAP_FORMATS["lanelet2"]).read_text()
    nodes = {
        int(node): {k: float(v) for k, v in _TAG.findall(body)}
        for node, body in _NODE.findall(text)
    }
    assert len(nodes) == len(points) > 30000
    for node, tags in nodes.items():
        assert (tags["local_x"], tags["local_y"], tags["ele"]) == pytest.approx(
            points[node], abs=1e-3
        ), node
    assert points[4] == pytest.approx(_NODE_4, abs=1e-3)
    assert "lat=" in text and 'k="type"' in text
    before = (tmp_path / "shifted" / shifted / MAP_FORMATS["lanelet2"]).read_text()
    if case == "mgrs":
        assert map_id == shifted and text == before
    else:
        assert map_id != shifted
