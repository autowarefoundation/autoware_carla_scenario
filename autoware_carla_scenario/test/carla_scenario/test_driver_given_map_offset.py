"""The offset a given Lanelet2 map is moved into the ``local`` frame by:
only the run's own map is in the map frame (``_given_map_offset``)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from autoware_carla_scenario.coordinate import map_manager
from autoware_carla_scenario.entity.carla_driver_entity import _given_map_offset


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
