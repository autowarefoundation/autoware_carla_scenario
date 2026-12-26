"""The crosswalks, as the driver policy is told them.

:mod:`~autoware_carla_scenario.driver.crosswalks` writes every
``subtype=crosswalk`` lanelet of the run's Lanelet2 map into the map set, in
the policy's ``local`` frame, listed in its manifest, for stl_driver's
``yield_at_crosswalk``.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("lanelet2")

from autoware_carla_scenario.driver.crosswalks import (  # noqa: E402
    CROSSWALKS_VERSION,
    crosswalks_document,
    crosswalks_key,
    map_crosswalks,
    road_stretch,
    write_crosswalks,
)
from autoware_carla_scenario.driver.hdmap_files import (  # noqa: E402
    CROSSWALKS_FILE,
    MANIFEST_FILE,
)

from . import _route_maps as rm  # noqa: E402


def _features(lanelet_map: Any) -> Any:
    from autoware_carla_scenario.route.geometry import MapFeatures
    from autoware_carla_scenario.sweeper.constraints import create_routing_graph

    return MapFeatures(lanelet_map, create_routing_graph(lanelet_map))


@pytest.fixture(scope="module")
def features() -> Any:
    return _features(rm.crossroads())


def _manifest(directory: Path) -> Path:
    path = directory / MANIFEST_FILE
    path.write_text(json.dumps({"map_id": "m", "formats": {}}), encoding="utf-8")
    return path


def test_every_crosswalk_is_listed_with_its_bounds(features: Any) -> None:
    """By lanelet id, each bound as the map draws it: across the road."""
    crosswalks = map_crosswalks(features)
    assert [c[0] for c in crosswalks] == [rm.CROSSWALK_W, rm.CROSSWALK_E]
    _, left, right, _ = crosswalks[0]
    assert left == ((-16.0, -7.0), (-16.0, 7.0))
    assert right == ((-14.0, -7.0), (-14.0, 7.0))


def test_the_file_is_in_the_local_frame_and_listed_in_the_manifest(
    features: Any, tmp_path: Path
) -> None:
    manifest = _manifest(tmp_path)
    assert write_crosswalks(tmp_path, features, (100.0, -200.0), "abc")
    document = json.loads((tmp_path / CROSSWALKS_FILE).read_text(encoding="utf-8"))
    key = crosswalks_key("abc", (100.0, -200.0))
    assert document["version"] == CROSSWALKS_VERSION
    assert document["frame"] == "local"
    assert document["key"] == key
    first = document["crosswalks"][0]
    assert first["id"] == rm.CROSSWALK_W
    assert first["left"] == [[-116.0, 193.0], [-116.0, 207.0]]
    assert first["right"] == [[-114.0, 193.0], [-114.0, 207.0]]
    listed = json.loads(manifest.read_text(encoding="utf-8"))
    assert listed["crosswalks"] == {
        "path": CROSSWALKS_FILE,
        "version": CROSSWALKS_VERSION,
        "key": key,
    }
    assert listed["map_id"] == "m"


def test_it_is_written_only_when_the_map_or_offset_changed(
    features: Any, tmp_path: Path
) -> None:
    manifest = _manifest(tmp_path)
    assert write_crosswalks(tmp_path, features, (0.0, 0.0), "abc")
    stamp = (tmp_path / CROSSWALKS_FILE).stat().st_mtime_ns
    listed = manifest.stat().st_mtime_ns
    assert not write_crosswalks(tmp_path, features, (0.0, 0.0), "abc")
    assert (tmp_path / CROSSWALKS_FILE).stat().st_mtime_ns == stamp
    assert manifest.stat().st_mtime_ns == listed
    assert write_crosswalks(tmp_path, features, (1.0, 0.0), "abc")
    assert write_crosswalks(tmp_path, features, (1.0, 0.0), "abd")
    # The stop lines' key is another: the two files never take each other's.
    from autoware_carla_scenario.driver.stop_signs import stop_lines_key

    assert crosswalks_key("abd", (1.0, 0.0)) != stop_lines_key("abd", (1.0, 0.0))


def test_a_map_without_any_writes_an_empty_file(tmp_path: Path) -> None:
    assert crosswalks_document([], (0.0, 0.0), "k")["crosswalks"] == []
    assert write_crosswalks(tmp_path, _features(rm.stacked()), (0.0, 0.0), "k")
    document = json.loads((tmp_path / CROSSWALKS_FILE).read_text(encoding="utf-8"))
    assert document["crosswalks"] == []
    # No manifest: no map set, nothing listed.
    assert not (tmp_path / MANIFEST_FILE).exists()


def test_without_a_loaded_map_the_run_goes_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from autoware_carla_scenario.coordinate.map_manager import MapManager
    from autoware_carla_scenario.entity import carla_driver_entity

    class _Unloaded:
        @property
        def lanelet2_path(self) -> Any:
            raise RuntimeError(
                "MapManager is not initialized. Call initialize() first."
            )

    monkeypatch.setattr(
        MapManager, "get_instance", classmethod(lambda cls: _Unloaded())
    )
    with caplog.at_level(logging.WARNING):
        carla_driver_entity._write_crosswalks(tmp_path)
    assert not (tmp_path / CROSSWALKS_FILE).exists()
    assert "yields at no crosswalk" in caplog.text


def test_the_stl_driver_policy_reads_what_is_written(
    features: Any, tmp_path: Path
) -> None:
    """The contract end to end: the file listed in the manifest, read by the
    policy, gives the crosswalks a route along the W road crosses, in order,
    with their ends."""
    np = pytest.importorskip("numpy")
    policy = pytest.importorskip("stl_driver.policy")

    _manifest(tmp_path)
    offset = (100.0, -200.0)
    write_crosswalks(tmp_path, features, offset, "abc")
    manifest = tmp_path / MANIFEST_FILE
    path = policy._listed_crosswalks(str(tmp_path), manifest.stat().st_mtime_ns)
    assert path == tmp_path / CROSSWALKS_FILE
    crosswalks = policy._Crosswalks(path)
    # Eastbound through the junction, on the W road's eastbound lane.
    xs = np.linspace(-60.0, 60.0, 121)
    route = np.stack([xs - offset[0], np.full_like(xs, -1.75) - offset[1]], axis=1)
    found = crosswalks.crossings(route)
    assert [c["id"] for c in found] == [rm.CROSSWALK_W, rm.CROSSWALK_E]
    assert found[0]["route_m"] == pytest.approx(44.0)
    assert found[1]["route_m"] == pytest.approx(74.0)
    assert found[0]["ends"] == [
        [[-116.0, 193.0], [-114.0, 193.0]],
        [[-116.0, 207.0], [-114.0, 207.0]],
    ]


#: A divided road: an eastbound carriageway (y -1.75..1.75), a median, and a
#: westbound one (y 4..7.5) -- a junction's lanelet, say, which the ego's
#: route never takes -- under a crosswalk drawn from y = -4 to y = 10 at
#: x 19..21, onto the pavement either side.
CROSSWALK = 991


def _divided() -> Any:
    from lanelet2.core import AttributeMap, Lanelet, LaneletMap, LineString3d, Point3d

    ids = iter(range(40_000, 50_000))

    def line(points: list[tuple[float, float]]) -> Any:
        return LineString3d(
            next(ids),
            [Point3d(next(ids), x, y, 0.0) for x, y in points],
            AttributeMap({"type": "line_thin", "subtype": "solid"}),
        )

    road = {"type": "lanelet", "subtype": "road", "location": "urban", "one_way": "yes"}
    lanelet_map = LaneletMap()
    lanelet_map.add(
        Lanelet(
            981,
            line([(0, 1.75), (40, 1.75)]),
            line([(0, -1.75), (40, -1.75)]),
            AttributeMap(road),
        )
    )
    lanelet_map.add(
        Lanelet(
            982,
            line([(40, 4.0), (0, 4.0)]),
            line([(40, 7.5), (0, 7.5)]),
            AttributeMap({**road, "turn_direction": "right"}),
        )
    )
    lanelet_map.add(
        Lanelet(
            CROSSWALK,
            line([(19, -4.0), (19, 10.0)]),
            line([(21, -4.0), (21, 10.0)]),
            AttributeMap({"type": "lanelet", "subtype": "crosswalk"}),
        )
    )
    return lanelet_map


def test_the_stretch_over_the_road_covers_every_road_lanelet_under_it() -> None:
    """From the near carriageway's far kerb to the far one's: the lanes off
    the route and the median between included, the pavement past either
    edge not."""
    (crosswalk,) = map_crosswalks(_features(_divided()))
    lanelet_id, _, _, road = crosswalk
    assert lanelet_id == CROSSWALK
    assert road is not None
    assert road[0] == pytest.approx(2.25, abs=0.25)
    assert road[1] == pytest.approx(11.5, abs=0.25)
    # Over no road at all: none.
    assert (
        road_stretch(((0.0, 50.0), (0.0, 60.0)), ((2.0, 50.0), (2.0, 60.0)), []) is None
    )


def test_the_policy_reads_the_stretch_over_the_road(tmp_path: Path) -> None:
    """Written as ``road_m`` and read as where the road's edges cross it,
    whatever the map set says of the route's own stretch of road."""
    np = pytest.importorskip("numpy")
    policy = pytest.importorskip("stl_driver.policy")

    _manifest(tmp_path)
    write_crosswalks(tmp_path, _features(_divided()), (0.0, 0.0), "abc")
    document = json.loads((tmp_path / CROSSWALKS_FILE).read_text(encoding="utf-8"))
    (entry,) = document["crosswalks"]
    assert len(entry["road_m"]) == 2
    crosswalks = policy._Crosswalks(tmp_path / CROSSWALKS_FILE)

    class _NearCarriagewayOnly:
        def drivable_extent(
            self, points: Any, headings: Any, reach_m: float = 20.0
        ) -> Any:
            return np.array([1.75]), np.array([1.75])

    route = np.stack([np.linspace(0.0, 40.0, 41), np.zeros(41)], axis=1)
    (found,) = crosswalks.crossings(route, _NearCarriagewayOnly())
    (e0, e1) = np.asarray(found["road_ends"])
    assert e0[:, 1] == pytest.approx([-1.75, -1.75], abs=0.25)
    assert e1[:, 1] == pytest.approx([7.5, 7.5], abs=0.25)
