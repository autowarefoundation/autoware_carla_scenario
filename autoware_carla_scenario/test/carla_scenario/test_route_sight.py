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

from autoware_carla_scenario.authoring.models import JunctionSegment, RouteSearch
from autoware_carla_scenario.maps.cache import GitMapCache, is_lfs_pointer
from autoware_carla_scenario.maps.resolver import resolve_map
from autoware_carla_scenario.route import sight
from autoware_carla_scenario.route.geometry import MapFeatures
from autoware_carla_scenario.route.model import (
    SIGHT_KEYS,
    JunctionSegmentSpec,
    Range,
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


def _background(points: np.ndarray) -> sight.Background:
    return sight.Background(StaticOcclusion(points))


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
    features = MapFeatures(lanelet_map, graph, _background(points))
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
    features = MapFeatures(lanelet_map, graph, _background(points))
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

    def test_the_traffic_keys_follow_the_maps_traffic_side(
        self, road: tuple[Any, Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Right-hand traffic: the building on the left hides the offside.
        points = np.concatenate([_ground(), _corner_building()])
        assert _from_west(_find(road, points, sight_offside={"max": 20}))
        assert not _from_west(_find(road, points, sight_kerb={"max": 20}))
        assert _from_west(_find(road, points, sight_kerb={"min": 50}))
        # The same map read as left-hand traffic: the left is the kerb.
        monkeypatch.setattr(MapFeatures, "traffic_side", lambda self: "right")
        assert _from_west(_find(road, points, sight_kerb={"max": 20}))
        assert not _from_west(_find(road, points, sight_offside={"max": 20}))

    def test_a_map_that_does_not_tell_its_traffic_side_refuses_the_traffic_keys(
        self, road: tuple[Any, Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(MapFeatures, "traffic_side", lambda self: None)
        with pytest.raises(ValueError, match="traffic side"):
            _find(road, _ground(), sight_kerb={"max": 20})
        # A direction key does not need it.
        assert _from_west(_find(road, _ground(), sight_left={"min": 50}))

    def test_a_range_holding_every_sight_reads_no_point_cloud(
        self, road: tuple[Any, Any]
    ) -> None:
        lanelet_map, graph = road
        for wanted in ({"min": 0}, {"max": 100}, {"min": 0, "max": 250}):
            spec = parse_route_search(
                {"segments": [{"kind": "junction", "sight_kerb": wanted}]}
            )
            assert find_route_matches(spec, lanelet_map, graph)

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

    @pytest.mark.parametrize(
        ("wanted", "asked"),
        [
            ({"min": 0}, False),
            ({"max": 100}, False),
            ({"min": 0, "max": 1000}, False),
            ({"min": 0.5}, True),
            ({"max": 99.5}, True),
            (100, True),
            (0, True),
        ],
    )
    def test_only_a_range_ruling_a_sight_out_asks_for_it(
        self, wanted: Any, asked: bool
    ) -> None:
        for key in ("sight_left", "sight_kerb"):
            spec = parse_route_search({"segments": [{"kind": "junction", key: wanted}]})
            assert spec.needs_sight is asked

    @pytest.mark.parametrize(
        ("traffic_side", "kerb", "offside"),
        [("left", "right", "left"), ("right", "left", "right")],
    )
    def test_the_traffic_keys_are_sides_by_the_traffic(
        self, traffic_side: str, kerb: str, offside: str
    ) -> None:
        spec = parse_route_search(
            {
                "segments": [
                    {
                        "kind": "junction",
                        "sight_kerb": {"max": 20},
                        "sight_offside": {"min": 40},
                        "sight_opposite": {"max": 90},
                    }
                ]
            }
        )
        seg = _junction_of(spec.by_traffic(lambda: traffic_side))
        assert seg.sight(kerb) == Range(None, 20.0)
        assert seg.sight(offside) == Range(40.0, None)
        assert seg.sight_opposite == Range(None, 90.0)
        assert not seg.sight_kerb.is_set and not seg.sight_offside.is_set
        with pytest.raises(ValueError, match="traffic side"):
            spec.by_traffic(lambda: None)

    def test_a_direction_key_needs_no_traffic_side(self) -> None:
        spec = parse_route_search(
            {"segments": [{"kind": "junction", "sight_right": {"max": 20}}]}
        )
        assert spec.by_traffic(lambda: None) is spec

    def test_a_side_by_direction_and_by_the_traffic_is_refused(self) -> None:
        # Which of sight_left and sight_kerb is which side depends on the map.
        with pytest.raises(ValueError, match="sight_left .* sight_kerb"):
            parse_route_search(
                {
                    "segments": [
                        {
                            "kind": "junction",
                            "sight_left": {"max": 90},
                            "sight_kerb": {"max": 20},
                        }
                    ]
                }
            )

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

    def test_the_document_carries_the_traffic_keys(self) -> None:
        route = RouteSearch.model_validate(
            {"segments": [{"kind": "junction", "sight_kerb": {"max": 20}}]}
        )
        assert route.segments[0].summary().endswith("sight kerb <= 20 m")
        spec = parse_route_search(route.to_sweep_dict())
        assert _junction_of(spec).sight("kerb").max == pytest.approx(20.0)

    def test_the_document_has_every_sight_key(self) -> None:
        assert {
            key for key in JunctionSegment.model_fields if key.startswith("sight_")
        } == set(SIGHT_KEYS)

    @pytest.mark.parametrize(
        ("wanted", "bounds", "shown"),
        [
            ({"min": 0}, (None, None), None),
            ({"min": 0, "max": 250}, (None, None), None),
            ({"min": 0, "max": 20}, (None, 20.0), "<= 20 m"),
            ({"min": 30, "max": 100}, (30.0, None), ">= 30 m"),
        ],
    )
    def test_a_bound_holding_every_sight_is_parsed_open(
        self, wanted: dict[str, float], bounds: tuple[Any, Any], shown: Any
    ) -> None:
        # The search and the editor's summary read the range alike.
        route = RouteSearch.model_validate(
            {"segments": [{"kind": "junction", "sight_offside": wanted}]}
        )
        sight = _junction_of(parse_route_search(route.to_sweep_dict())).sight_offside
        assert (sight.min, sight.max) == bounds
        summary = route.segments[0].summary()
        if shown is None:
            assert "sight" not in summary
        else:
            assert summary.endswith(f"sight offside {shown}")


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
        assert len(sight.require_background(osm).occlusion) > 0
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
        assert _from_west(
            find_route_matches(spec, lanelet_map, graph, lanelet2_path=osm)
        )

    def test_a_point_cloud_outside_a_pack_s_autoware_map_is_not_read(
        self, tmp_path: Path
    ) -> None:
        with pytest.raises(ValueError, match="content pack"):
            sight.require_background(_pack(tmp_path, asset=False))

    def test_pack_background_reads_a_pack_s_and_nothing_else(
        self, tmp_path: Path
    ) -> None:
        osm = _pack(tmp_path / "with")
        background = sight.pack_background(osm)
        assert background is not None and len(background.occlusion) > 0
        # Read once per process.
        assert sight.pack_background(osm) is background
        assert sight.pack_background(_pack(tmp_path / "without", asset=False)) is None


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

    background = sight.pack_background(osm)

    assert background is not None and len(background.occlusion) > 0
    assert not is_lfs_pointer(pcd)
    assert (pack / "Content/Config/roadgen_asset.json").is_file()


class TestTheSightCache:
    """Sight distances are kept on disk (route/sight.py's SightCache): another
    process measures none of them again."""

    def _search(self, road: tuple[Any, Any], osm: Path) -> list[Any]:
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
        return _from_west(
            find_route_matches(spec, lanelet_map, graph, lanelet2_path=osm)
        )

    def test_a_second_process_reads_what_the_first_measured(
        self, road: tuple[Any, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(sight.SIGHT_CACHE_ENV, str(tmp_path / "sight"))
        osm = _pack(tmp_path)
        first = self._search(road, osm)
        assert first
        files = list((tmp_path / "sight").glob("*.jsonl"))
        assert len(files) == 1 and files[0].read_text().strip()

        # Another process: nothing in memory, and no measuring.
        monkeypatch.setattr(sight, "_BY_SOURCE", {})

        def measured(*_args: Any, **_kwargs: Any) -> dict[str, float]:
            raise AssertionError("measured again")

        monkeypatch.setattr(sight, "junction_sight", measured)
        assert len(self._search(road, osm)) == len(first)

    def test_another_point_cloud_is_another_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(sight.SIGHT_CACHE_ENV, str(tmp_path / "sight"))
        one = _pack(tmp_path / "one")
        two = _pack(tmp_path / "two")
        pcd = two.parent / "pointcloud_map.pcd"
        _write_pcd(pcd, _ground())
        caches = [sight.require_background(osm).sight_cache for osm in (one, two)]
        assert caches[0].path is not None and caches[1].path is not None
        assert caches[0].path != caches[1].path

    def test_off_keeps_them_in_memory_only(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(sight.SIGHT_CACHE_ENV, "off")
        cache = sight.require_background(_pack(tmp_path)).sight_cache
        assert cache.path is None
        cache.put((1, 2), {"left": 3.0})
        assert cache.get((1, 2)) == {"left": 3.0}

    def test_what_another_process_appended_is_read_on_a_miss(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "c.jsonl"
        mine = sight.SightCache(path)
        theirs = sight.SightCache(path)
        theirs.put((5,), {"left": 7.0})
        assert mine.get((5,)) == {"left": 7.0}

    def test_a_broken_line_is_skipped(self, tmp_path: Path) -> None:
        path = tmp_path / "c.jsonl"
        path.write_text('{"key": "1,2", "sight": {"left": 12.0}}\n{"key": "3,')
        cache = sight.SightCache(path)
        assert cache.get((1, 2)) == {"left": 12.0}
        assert cache.get((3,)) is None
        cache.put((3,), {"right": 4.0})
        assert sight.SightCache(path).get((3,)) == {"right": 4.0}

    def test_a_hit_refreshes_the_file_s_mtime(self, tmp_path: Path) -> None:
        # #4246: the editor's preview prunes the derived data by mtime, so a
        # file read is one used.
        path = tmp_path / "c.jsonl"
        path.write_text('{"key": "1,2", "sight": {"left": 12.0}}\n')
        os.utime(path, (1_000, 1_000))
        cache = sight.SightCache(path)
        assert cache.get((9,)) is None
        assert path.stat().st_mtime == 1_000  # a miss is no use
        assert cache.get((1, 2)) == {"left": 12.0}
        assert path.stat().st_mtime > 1_000

    def test_a_file_that_cannot_be_touched_is_still_read(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = tmp_path / "c.jsonl"
        path.write_text('{"key": "1,2", "sight": {"left": 12.0}}\n')

        def read_only(*_args: object, **_kwargs: object) -> None:
            raise PermissionError("read-only file system")

        monkeypatch.setattr(os, "utime", read_only)
        assert sight.SightCache(path).get((1, 2)) == {"left": 12.0}
