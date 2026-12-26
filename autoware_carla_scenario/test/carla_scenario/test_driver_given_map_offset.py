"""The driver's map set's Lanelet2 map (``_driver_lanelet2_path``) and the
offset it is moved into the ``local`` frame by: only the run's own map is in
the map frame (``_given_map_offset``)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from autoware_carla_scenario.coordinate import map_manager
from autoware_carla_scenario.entity.carla_driver_entity import (
    _driver_lanelet2_path,
    _given_map_offset,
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
