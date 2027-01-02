"""A queue's MapManager reads the maps this process shares: a multirun starts
a queue a case, and the Lanelet2 map, its routing graph and route features,
and the OpenDRIVE road network are read once, not once a case."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from autoware_carla_scenario.coordinate import map_manager
from autoware_carla_scenario.coordinate.map_cache import LOADED_MAPS_ENV, loaded_maps
from autoware_carla_scenario.coordinate.map_manager import (
    MapManager,
    shared_road_network,
)
from autoware_carla_scenario.maps import road_network
from autoware_carla_scenario.sweeper.map_loader import load_lanelet2_map

from .test_loaded_map_cache import _OSM, _XODR


@pytest.fixture(autouse=True)
def _own_caches(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.delenv(LOADED_MAPS_ENV, raising=False)
    loaded_maps.clear()
    map_manager._ROAD_NETWORKS.clear()
    MapManager.reset()
    yield
    MapManager.reset()
    loaded_maps.clear()
    map_manager._ROAD_NETWORKS.clear()


@pytest.fixture
def files(tmp_path: Path) -> tuple[Path, Path]:
    (tmp_path / "lanelet2_map.osm").write_text(_OSM)
    (tmp_path / "map.xodr").write_text(_XODR)
    return tmp_path / "lanelet2_map.osm", tmp_path / "map.xodr"


@pytest.fixture
def opened(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """Each OpenDRIVE file parsed, in order."""
    read: list[Path] = []
    real = road_network.open_road_network

    def counted(path: Path) -> Any:
        read.append(path)
        return real(path)

    monkeypatch.setattr(road_network, "open_road_network", counted)
    return read


def _initialize(files: tuple[Path, Path]) -> MapManager:
    MapManager.reset()
    manager = MapManager.get_instance()
    manager.initialize(xodr_path=files[1], lanelet2_path=files[0])
    return manager


def test_the_next_queue_reads_no_map_again(
    files: tuple[Path, Path], opened: list[Path]
) -> None:
    first = _initialize(files)
    lanelet_map, network = first.lanelet_map, first.road_network
    graph, features = first.routing_graph, first.features
    second = _initialize(files)
    assert second.lanelet_map is lanelet_map
    assert second.road_network is network
    assert second.routing_graph is graph
    assert second.features is features
    assert opened == [files[1]]


def test_the_map_is_the_sweepers(files: tuple[Path, Path]) -> None:
    """Keyed as the sweeper keys it: an expansion and the run after it on
    the same files read one map."""
    swept = load_lanelet2_map(files[0], files[1], cached=True)
    assert _initialize(files).lanelet_map is swept


def test_an_edited_file_is_read_again(
    files: tuple[Path, Path], opened: list[Path]
) -> None:
    first = _initialize(files)
    lanelet_map, network = first.lanelet_map, first.road_network
    stat = files[1].stat()
    os.utime(files[1], ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    stat = files[0].stat()
    os.utime(files[0], ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    second = _initialize(files)
    assert second.road_network is not network
    assert second.lanelet_map is not lanelet_map
    assert opened == [files[1], files[1]]


def test_nothing_is_kept_with_a_cache_of_none(
    files: tuple[Path, Path], opened: list[Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(LOADED_MAPS_ENV, "0")
    first = _initialize(files)
    lanelet_map, network = first.lanelet_map, first.road_network
    second = _initialize(files)
    assert second.lanelet_map is not lanelet_map
    assert second.road_network is not network
    assert len(loaded_maps) == 0
    assert len(map_manager._ROAD_NETWORKS) == 0


def test_a_failed_read_is_not_kept(
    files: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    real = road_network.open_road_network
    calls: list[Path] = []

    def fail_once(path: Path) -> Any:
        calls.append(path)
        if len(calls) == 1:
            raise ValueError("OpenDRIVE road 1: broken")
        return real(path)

    monkeypatch.setattr(road_network, "open_road_network", fail_once)
    with pytest.raises(ValueError, match="broken"):
        shared_road_network(files[1])
    assert len(map_manager._ROAD_NETWORKS) == 0
    network = shared_road_network(files[1])
    assert shared_road_network(files[1]) is network
    assert len(calls) == 2


def test_the_least_recently_used_network_is_let_go(
    tmp_path: Path, opened: list[Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(LOADED_MAPS_ENV, "1")
    one, two = tmp_path / "one.xodr", tmp_path / "two.xodr"
    one.write_text(_XODR)
    two.write_text(_XODR)
    shared_road_network(one)
    shared_road_network(two)
    shared_road_network(one)
    assert opened == [one, two, one]
    assert list(map_manager._ROAD_NETWORKS) == [map_manager.file_identity(one)]
