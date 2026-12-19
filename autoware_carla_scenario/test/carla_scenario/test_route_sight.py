"""Sight distances at junctions, against a content pack's point cloud map
(route/sight.py, on mini-carla's static background, mini_carla.occlusion).

On the synthetic crossroads of :mod:`._route_maps`, the ego coming in from the
west: a building on the NW corner hides the road from the north (its left),
and nothing hides the one from the south (its right).
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from autoware_carla_scenario.authoring.models import RouteSearch
from autoware_carla_scenario.coordinate import projection
from autoware_carla_scenario.maps.cache import GitMapCache, is_lfs_pointer
from autoware_carla_scenario.maps.resolver import resolve_map
from autoware_carla_scenario.route import sight
from autoware_carla_scenario.route.geometry import MapFeatures
from autoware_carla_scenario.route.model import (
    JunctionSegmentSpec,
    RouteSearchSpec,
    parse_route_search,
)
from autoware_carla_scenario.route.search import find_route_matches

from . import _route_maps as rm

# mini-carla's static background, in its wheel from 1.5 (Linux only).
_occlusion = pytest.importorskip("mini_carla.occlusion")


def StaticOcclusion(points: np.ndarray) -> Any:  # noqa: N802 -- reads as a class
    """mini-carla's static background of *points*."""
    return _occlusion.Occlusion.from_points([tuple(p) for p in points.tolist()])


def _ground(half: float = 120.0, step: float = 1.0) -> np.ndarray:
    axis = np.arange(-half, half + step, step)
    xx, yy = np.meshgrid(axis, axis)
    return np.stack([xx.ravel(), yy.ravel(), np.zeros(xx.size)], axis=1)


def _wall(a: tuple[float, float], b: tuple[float, float], height: float) -> np.ndarray:
    """Points on a vertical wall from *a* to *b*, every 0.25 m."""
    length = float(np.hypot(b[0] - a[0], b[1] - a[1]))
    s = np.arange(0.0, length + 1e-9, 0.25)
    z = np.arange(0.0, height + 1e-9, 0.25)
    ss, zz = np.meshgrid(s, z)
    f = ss.ravel() / length
    x = a[0] + f * (b[0] - a[0])
    y = a[1] + f * (b[1] - a[1])
    return np.stack([x, y, zz.ravel()], axis=1)


def _corner_building() -> np.ndarray:
    """A building on the NW corner: walls along x = -6 and y = 6."""
    return np.concatenate(
        [_wall((-6.0, 6.0), (-6.0, 60.0), 8.0), _wall((-60.0, 6.0), (-6.0, 6.0), 8.0)]
    )


@pytest.fixture(scope="module")
def road() -> tuple[Any, Any]:
    lanelet_map = rm.crossroads()
    return lanelet_map, rm.routing_graph(lanelet_map)


def _find(road: tuple[Any, Any], points: np.ndarray, **junction: Any) -> list[Any]:
    lanelet_map, graph = road
    features = MapFeatures(lanelet_map, graph, StaticOcclusion(points))
    spec = parse_route_search(
        {
            "segments": [
                {"kind": "lane"},
                {"kind": "junction", "turn": "straight", **junction},
                {"kind": "lane"},
            ],
            "max_matches": 1000,
        }
    )
    return find_route_matches(spec, lanelet_map, graph, features=features)


def _from_west(matches: list[Any]) -> list[Any]:
    return [m for m in matches if rm.J[("W", "E")] in m.lanelet_ids]


def _sight(road: tuple[Any, Any], points: np.ndarray) -> dict[str, float]:
    lanelet_map, graph = road
    features = MapFeatures(lanelet_map, graph, StaticOcclusion(points))
    way = [lanelet_map.laneletLayer[rm.J[("W", "E")]]]
    return features.junction_sight(way, lanelet_map.laneletLayer[rm.W_IN2])


class TestJunctionSight:
    def test_the_corner_building_shortens_the_sight_on_the_left_only(
        self, road: tuple[Any, Any]
    ) -> None:
        open_sight = _sight(road, _ground())
        blind = _sight(road, np.concatenate([_ground(), _corner_building()]))
        assert open_sight["left"] == pytest.approx(100.0)
        assert open_sight["right"] == pytest.approx(100.0)
        assert blind["left"] < 10.0
        assert blind["right"] == pytest.approx(100.0)

    def test_a_pole_hides_no_car(self, road: tuple[Any, Any]) -> None:
        # A lamp post at the corner, on the line to the road from the north.
        pole = _wall((-7.0, 6.0), (-6.8, 6.0), 8.0)
        assert _sight(road, np.concatenate([_ground(), pole]))["left"] == (
            pytest.approx(100.0)
        )

    def test_a_low_wall_hides_no_car(self, road: tuple[Any, Any]) -> None:
        wall = _wall((-60.0, 6.0), (-6.0, 6.0), 0.4)
        assert _sight(road, np.concatenate([_ground(), wall]))["left"] == (
            pytest.approx(100.0)
        )

    def test_the_search_selects_the_blind_corner(self, road: tuple[Any, Any]) -> None:
        points = np.concatenate([_ground(), _corner_building()])
        assert _from_west(_find(road, points, sight_left={"max": 20}))
        assert not _from_west(_find(road, points, sight_left={"min": 50}))
        assert _from_west(_find(road, _ground(), sight_left={"min": 50}))
        assert _from_west(_find(road, points, sight_right={"min": 50}))

    def test_a_map_without_a_point_cloud_is_refused(
        self, road: tuple[Any, Any]
    ) -> None:
        lanelet_map, graph = road
        spec = parse_route_search(
            {"segments": [{"kind": "junction", "sight_left": {"max": 20}}]}
        )
        with pytest.raises(ValueError, match="point cloud map"):
            find_route_matches(spec, lanelet_map, graph)

    def test_no_sight_asked_reads_no_point_cloud(self, road: tuple[Any, Any]) -> None:
        lanelet_map, graph = road
        spec = parse_route_search({"segments": [{"kind": "junction"}]})
        assert find_route_matches(spec, lanelet_map, graph)


def _junction_of(spec: RouteSearchSpec) -> JunctionSegmentSpec:
    seg = spec.segments[0]
    assert isinstance(seg, JunctionSegmentSpec)
    return seg


class TestTheSightKeys:
    def test_parsed_as_ranges(self) -> None:
        spec = parse_route_search(
            {
                "segments": [
                    {"kind": "junction", "sight_left": {"max": 20}, "sight_right": 30}
                ]
            }
        )
        seg = _junction_of(spec)
        assert seg.sight("left").max == 20.0
        assert seg.sight("right").min == seg.sight("right").max == 30.0
        assert spec.needs_sight

    def test_unset_needs_none(self) -> None:
        assert not parse_route_search({"segments": [{"kind": "junction"}]}).needs_sight

    def test_a_negative_sight_is_refused(self) -> None:
        with pytest.raises(ValueError, match="sight_left.min"):
            parse_route_search(
                {"segments": [{"kind": "junction", "sight_left": {"min": -1}}]}
            )

    def test_the_document_carries_them(self) -> None:
        route = RouteSearch.model_validate(
            {"segments": [{"kind": "junction", "sight_opposite": {"min": 40}}]}
        )
        assert route.segments[0].summary().endswith("sight opposite >= 40 m")
        spec = parse_route_search(route.to_sweep_dict())
        assert _junction_of(spec).sight("opposite").min == pytest.approx(40.0)


def _write_pcd(path: Path, points: np.ndarray) -> None:
    header = (
        "VERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n"
        f"WIDTH {len(points)}\nHEIGHT 1\nPOINTS {len(points)}\nDATA binary\n"
    )
    path.write_bytes(header.encode() + points.astype("<f4").tobytes())


def _pack(root: Path, asset: bool = True) -> Path:
    """A content pack holding an Autoware map directory with a point cloud
    map of the NW corner building, listed in its asset file when *asset*;
    returns the Lanelet2 map's path."""
    pack = root / "TownPack"
    auto = pack / "Content/HDMaps/Town/autoware"
    auto.mkdir(parents=True)
    (pack / "Content/Config").mkdir()
    (pack / "carla-pack.json").write_text('{"name": "TownPack"}')
    if asset:
        (pack / "Content/Config/roadgen_asset.json").write_text(
            '{"schema": 1, "maps": {"Town": {"formats": {"autoware": '
            '{"type": "directory", "path": "Content/HDMaps/Town/autoware"}}}}}'
        )
    _write_pcd(
        auto / "pointcloud_map.pcd", np.concatenate([_ground(), _corner_building()])
    )
    osm = auto / "lanelet2_map.osm"
    osm.write_text("")
    return osm


class TestThePacksPointCloud:
    def test_a_pack_s_autoware_map_has_one(
        self, road: tuple[Any, Any], tmp_path: Path
    ) -> None:
        lanelet_map, graph = road
        osm = _pack(tmp_path)
        projection._SOURCES[lanelet_map] = osm
        try:
            assert len(sight.occlusion_for(lanelet_map)) > 0
            spec = parse_route_search(
                {
                    "segments": [
                        {"kind": "lane"},
                        {
                            "kind": "junction",
                            "turn": "straight",
                            "sight_left": {"max": 20},
                        },
                        {"kind": "lane"},
                    ],
                    "max_matches": 1000,
                }
            )
            assert _from_west(find_route_matches(spec, lanelet_map, graph))
        finally:
            projection._SOURCES.pop(lanelet_map, None)

    def test_a_point_cloud_outside_a_pack_s_autoware_map_is_not_read(
        self, road: tuple[Any, Any], tmp_path: Path
    ) -> None:
        lanelet_map, _graph = road
        osm = _pack(tmp_path, asset=False)
        projection._SOURCES[lanelet_map] = osm
        try:
            with pytest.raises(ValueError, match="content pack"):
                sight.occlusion_for(lanelet_map)
        finally:
            projection._SOURCES.pop(lanelet_map, None)

    def test_pack_occlusion_reads_a_pack_s_and_nothing_else(
        self, tmp_path: Path
    ) -> None:
        osm = _pack(tmp_path / "with")
        background = sight.pack_occlusion(osm)
        assert background is not None and len(background) > 0
        # Read once per process.
        assert sight.pack_occlusion(osm) is background
        assert sight.pack_occlusion(_pack(tmp_path / "without", asset=False)) is None


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        check=True,
        capture_output=True,
        env={
            **os.environ,
            "GIT_AUTHOR_NAME": "Test",
            "GIT_AUTHOR_EMAIL": "test@example.com",
            "GIT_COMMITTER_NAME": "Test",
            "GIT_COMMITTER_EMAIL": "test@example.com",
        },
    )


@pytest.mark.skipif(shutil.which("git-lfs") is None, reason="needs git-lfs")
def test_a_pack_from_a_map_source_fetches_its_files_and_point_cloud(
    tmp_path: Path,
) -> None:
    """A map.source resolve checks out the map's directory with its point
    cloud a git-lfs pointer, and not the pack's own files: the static
    background fetches both, and only then."""
    origin = tmp_path / "origin"
    origin.mkdir()
    _git(origin, "init", "--quiet", "--initial-branch", "main", ".")
    _git(origin, "lfs", "install", "--local")
    _git(origin, "lfs", "track", "*.pcd")
    _pack(origin)
    _git(origin, "add", "-A")
    _git(origin, "commit", "--quiet", "-m", "pack")

    resolved = resolve_map(
        f"git+file://{origin}@main#TownPack/Content/HDMaps/Town/autoware",
        cache=GitMapCache(tmp_path / "cache"),
    )
    osm = resolved.lanelet2_path
    pack = osm.parents[4]
    pcd = osm.parent / "pointcloud_map.pcd"
    assert is_lfs_pointer(pcd)
    assert not (pack / "carla-pack.json").exists()

    background = sight.pack_occlusion(osm)

    assert background is not None and len(background) > 0
    assert not is_lfs_pointer(pcd)
    assert (pack / "Content/Config/roadgen_asset.json").is_file()


class TestTheSightCache:
    """Sight distances are kept on disk (route/sight.py's SightCache): another
    process measures none of them again."""

    def _search(self, road: tuple[Any, Any]) -> list[Any]:
        lanelet_map, graph = road
        spec = parse_route_search(
            {
                "segments": [
                    {"kind": "lane"},
                    {"kind": "junction", "turn": "straight", "sight_left": {"max": 20}},
                    {"kind": "lane"},
                ],
                "max_matches": 1000,
            }
        )
        return _from_west(find_route_matches(spec, lanelet_map, graph))

    def test_a_second_process_reads_what_the_first_measured(
        self, road: tuple[Any, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        lanelet_map, _graph = road
        monkeypatch.setenv(sight.SIGHT_CACHE_ENV, str(tmp_path / "sight"))
        projection._SOURCES[lanelet_map] = _pack(tmp_path)
        try:
            first = self._search(road)
            assert first
            files = list((tmp_path / "sight").glob("*.jsonl"))
            assert len(files) == 1 and files[0].read_text().strip()

            # Another process: nothing in memory, and no measuring.
            monkeypatch.setattr(sight, "_CACHES", {})

            def measured(*_args: Any, **_kwargs: Any) -> dict[str, float]:
                raise AssertionError("measured again")

            monkeypatch.setattr(sight, "junction_sight", measured)
            assert len(self._search(road)) == len(first)
        finally:
            projection._SOURCES.pop(lanelet_map, None)

    def test_another_point_cloud_is_another_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(sight.SIGHT_CACHE_ENV, str(tmp_path / "sight"))
        one = _pack(tmp_path / "one")
        two = _pack(tmp_path / "two")
        pcd = two.parent / "pointcloud_map.pcd"
        _write_pcd(pcd, _ground())
        caches = []
        for osm in (one, two):
            lanelet_map: Any = type("FakeMap", (), {})()
            projection._SOURCES[lanelet_map] = osm
            assert sight.pack_occlusion(osm) is not None
            caches.append(sight.sight_cache_for(lanelet_map))
            projection._SOURCES.pop(lanelet_map, None)
        assert caches[0] is not None and caches[1] is not None
        assert caches[0].path != caches[1].path

    def test_off_keeps_none(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, road: tuple[Any, Any]
    ) -> None:
        lanelet_map, _graph = road
        monkeypatch.setenv(sight.SIGHT_CACHE_ENV, "0")
        monkeypatch.setattr(sight, "_CACHES", {})
        projection._SOURCES[lanelet_map] = _pack(tmp_path)
        try:
            sight.occlusion_for(lanelet_map)
            assert sight.sight_cache_for(lanelet_map) is None
        finally:
            projection._SOURCES.pop(lanelet_map, None)

    def test_a_broken_line_is_skipped(self, tmp_path: Path) -> None:
        path = tmp_path / "c.jsonl"
        path.write_text('{"key": "1,2", "sight": {"left": 12.0}}\n{"key": "3,')
        cache = sight.SightCache(path)
        assert cache.get((1, 2)) == {"left": 12.0}
        assert cache.get((3,)) is None
        cache.put((3,), {"right": 4.0})
        assert sight.SightCache(path).get((3,)) == {"right": 4.0}
