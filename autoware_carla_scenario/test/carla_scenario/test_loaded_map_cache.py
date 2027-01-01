"""Each map is read once per process and shared (coordinate/map_cache.py)."""

from __future__ import annotations

import gc
import logging
import os
import threading
import weakref
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from lanelet2.traffic_rules import Participants
from omegaconf import OmegaConf

from autoware_carla_scenario.coordinate.map_cache import (
    DEFAULT_LOADED_MAPS,
    LOADED_MAPS_ENV,
    loaded_maps,
    map_cache_size,
)
from autoware_carla_scenario.coordinate.map_manager import (
    build_routing_graph,
    create_routing_graph,
)
from autoware_carla_scenario.maps import MapPaths
from autoware_carla_scenario.route.geometry import map_features
from autoware_carla_scenario.sweeper import map_loader
from autoware_carla_scenario.sweeper.expand import load_sweep_map
from autoware_carla_scenario.sweeper.map_loader import load_lanelet2_map, load_map

_OSM = """<?xml version="1.0"?>
<osm version="0.6">
  <node id="1" lat="0.0001" lon="0.0001"/>
  <node id="2" lat="0.0001" lon="0.0005"/>
  <node id="3" lat="0.00007" lon="0.0001"/>
  <node id="4" lat="0.00007" lon="0.0005"/>
  <way id="5"><nd ref="1"/><nd ref="2"/><tag k="type" v="line_thin"/></way>
  <way id="6"><nd ref="3"/><nd ref="4"/><tag k="type" v="line_thin"/></way>
  <relation id="7">
    <member type="way" role="left" ref="5"/>
    <member type="way" role="right" ref="6"/>
    <tag k="type" v="lanelet"/><tag k="subtype" v="road"/>
    <tag k="location" v="urban"/><tag k="one_way" v="yes"/>
  </relation>
</osm>
"""
_XODR = (
    "<OpenDRIVE><header><geoReference>"
    "<![CDATA[+proj=tmerc +lat_0=0 +lon_0=0 +ellps=WGS84]]>"
    "</geoReference></header></OpenDRIVE>"
)


@pytest.fixture(autouse=True)
def _own_cache(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.delenv(LOADED_MAPS_ENV, raising=False)
    loaded_maps.clear()
    yield
    loaded_maps.clear()


@pytest.fixture
def reads(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The directory of each map the parser has read, in order."""
    read: list[str] = []
    real = map_loader.load_lanelet2

    def counted(path: Path, *args: Any) -> Any:
        read.append(Path(path).parent.name)
        return real(path, *args)

    monkeypatch.setattr(map_loader, "load_lanelet2", counted)
    return read


def _map(root: Path, name: str) -> MapPaths:
    directory = root / name
    directory.mkdir()
    osm, xodr = directory / "lanelet2_map.osm", directory / "map.xodr"
    osm.write_text(_OSM)
    xodr.write_text(_XODR)
    return MapPaths(lanelet2_path=osm, xodr_path=xodr, projector_type="utm")


def _touch(path: Path) -> None:
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))


def test_a_map_resolved_twice_is_read_once(
    tmp_path: Path, reads: list[str], caplog: pytest.LogCaptureFixture
) -> None:
    paths = _map(tmp_path, "a")
    cfg = OmegaConf.create(
        {"lanelet2_path": str(paths.lanelet2_path), "xodr_path": str(paths.xodr_path)}
    )
    with caplog.at_level(logging.INFO):
        first, second = load_sweep_map(cfg), load_sweep_map(cfg)
    assert first.lanelet_map is second.lanelet_map
    assert reads == ["a"]
    assert caplog.text.count("Loaded Lanelet2 map") == 1
    assert caplog.text.count("Anchoring") == 1


@pytest.mark.parametrize(
    ("size", "expected"),
    [(None, ["a", "b"]), ("1", ["a", "b", "a"]), ("0", ["a", "b", "a"])],
)
def test_maps_interleaved(
    tmp_path: Path,
    reads: list[str],
    monkeypatch: pytest.MonkeyPatch,
    size: str | None,
    expected: list[str],
) -> None:
    if size is not None:
        monkeypatch.setenv(LOADED_MAPS_ENV, size)
    a, b = _map(tmp_path, "a"), _map(tmp_path, "b")
    for paths in (a, b, a):
        load_map(paths)
    assert reads == expected
    assert len(loaded_maps) == (2 if size is None else int(size))


def test_the_least_recently_used_map_is_let_go(
    tmp_path: Path, reads: list[str]
) -> None:
    a, b, c = (_map(tmp_path, name) for name in "abc")
    for paths in (a, b, a, c, a, b):
        load_map(paths)
    assert reads == ["a", "b", "c", "b"]


def test_what_decides_the_map_gives_a_new_entry(
    tmp_path: Path, reads: list[str]
) -> None:
    paths = _map(tmp_path, "a")
    assert paths.lanelet2_path is not None and paths.xodr_path is not None
    seen = [load_map(paths)]

    def is_read_anew(changed: MapPaths) -> None:
        loaded = load_map(changed)
        assert all(loaded is not other for other in seen)
        assert load_map(changed) is loaded
        seen.append(loaded)

    _touch(paths.lanelet2_path)
    is_read_anew(paths)
    _touch(paths.xodr_path)
    is_read_anew(paths)
    is_read_anew(replace(paths, projector_type="mgrs"))
    is_read_anew(replace(paths, pack_sha256="1" * 64))
    is_read_anew(replace(paths, pack_sha256="2" * 64))
    # Its projection and origin come from the descriptor beside it.
    descriptor = paths.lanelet2_path.parent / "map_projector_info.yaml"
    descriptor.write_text("projector_type: LocalCartesianUTM\n")
    is_read_anew(paths)
    assert len(reads) == len(seen)


def test_a_failed_load_is_not_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = _map(tmp_path, "a")
    assert paths.lanelet2_path is not None
    failures: list[Path] = []

    def fail(path: Path, *args: Any) -> Any:
        failures.append(path)
        raise RuntimeError("the parser's own error")

    with monkeypatch.context() as broken:
        broken.setattr(map_loader, "load_lanelet2", fail)
        for _ in range(2):
            with pytest.raises(RuntimeError, match="the parser's own error"):
                load_map(paths)
    assert len(failures) == 2 and len(loaded_maps) == 0
    # The same files, readable now: nothing of the failure is remembered.
    assert 7 in load_map(paths).laneletLayer

    paths.lanelet2_path.unlink()
    with pytest.raises(FileNotFoundError, match="Lanelet2 file not found"):
        load_map(paths)


def test_routing_graphs_and_features_live_with_the_map(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(LOADED_MAPS_ENV, "1")
    lanelet_map = load_map(_map(tmp_path, "a"))
    graph = create_routing_graph(lanelet_map)
    assert create_routing_graph(lanelet_map) is graph
    assert build_routing_graph(lanelet_map, Participants.Vehicle) is graph
    walking = build_routing_graph(lanelet_map, Participants.Pedestrian)
    assert walking is not graph
    assert build_routing_graph(lanelet_map, Participants.Pedestrian) is walking
    features = map_features(lanelet_map)
    assert features.graph is graph
    assert map_features(lanelet_map) is features

    gone = weakref.ref(features)
    del features
    load_map(_map(tmp_path, "b"))
    gc.collect()
    assert gone() is None
    assert create_routing_graph(lanelet_map) is not graph


def test_an_uncached_map_is_the_callers_own(tmp_path: Path) -> None:
    paths = _map(tmp_path, "a")
    assert paths.lanelet2_path is not None
    shared = load_map(paths)
    args = (paths.lanelet2_path, paths.xodr_path, paths.projector_type)
    own = load_lanelet2_map(*args)
    assert own is not shared and load_lanelet2_map(*args) is not own
    assert load_lanelet2_map(*args, cached=True) is shared
    assert create_routing_graph(own) is not create_routing_graph(own)


def test_threads_asking_at_once_read_it_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = _map(tmp_path, "a")
    real = map_loader.load_lanelet2
    started, release = threading.Event(), threading.Event()
    reads: list[Path] = []

    def slow(path: Path, *args: Any) -> Any:
        reads.append(path)
        started.set()
        assert release.wait(30)
        return real(path, *args)

    monkeypatch.setattr(map_loader, "load_lanelet2", slow)
    found: list[Any] = []
    threads = [
        threading.Thread(target=lambda: found.append(load_map(paths))) for _ in range(4)
    ]
    for thread in threads:
        thread.start()
    assert started.wait(30)
    release.set()
    for thread in threads:
        thread.join(30)
    assert len(reads) == 1
    assert len(found) == 4 and all(each is found[0] for each in found)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="no fork here")
@pytest.mark.filterwarnings("ignore:.*fork.*:DeprecationWarning")
def test_a_fork_does_not_inherit_a_held_lock(tmp_path: Path) -> None:
    """The lanelet sweeper forks each case."""
    paths = _map(tmp_path, "a")
    load_map(paths)
    held, release = threading.Event(), threading.Event()

    def hold() -> None:
        with loaded_maps._lock:
            held.set()
            release.wait(30)

    thread = threading.Thread(target=hold)
    thread.start()
    assert held.wait(30)
    pid = os.fork()
    if pid == 0:
        free = loaded_maps._lock.acquire(timeout=5)
        os._exit(0 if free else 1)
    try:
        _, status = os.waitpid(pid, 0)
    finally:
        release.set()
        thread.join(30)
    assert os.waitstatus_to_exitcode(status) == 0


def test_the_bound_is_a_whole_number(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert map_cache_size() == DEFAULT_LOADED_MAPS
    paths = _map(tmp_path, "a")
    for bad in ("-1", "two", "1.5"):
        monkeypatch.setenv(LOADED_MAPS_ENV, bad)
        with pytest.raises(ValueError, match=LOADED_MAPS_ENV):
            load_map(paths)
