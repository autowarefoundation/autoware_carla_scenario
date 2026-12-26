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
    _, left, right = crosswalks[0]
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
