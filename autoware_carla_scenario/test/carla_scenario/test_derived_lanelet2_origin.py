"""The origin of the Lanelet2 map roadgen converts an OpenDRIVE-only map to,
when that OpenDRIVE has no usable ``geoReference`` (#3533)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterator
from unittest.mock import MagicMock, patch

import pytest

from autoware_carla_scenario.maps.cache import CACHE_ROOT_ENV

roadgen = pytest.importorskip("roadgen")

from autoware_carla_scenario import ScenarioQueue  # noqa: E402
from autoware_carla_scenario.coordinate.map_manager import MapManager  # noqa: E402
from autoware_carla_scenario.coordinate.projection import (  # noqa: E402
    NULL_ISLAND,
    map_origin,
)
from autoware_carla_scenario.maps.derived_lanelet2 import (  # noqa: E402
    DERIVED_LANELET2_PROJECTION,
    lanelet2_from_opendrive,
)
from autoware_carla_scenario.sweeper.map_loader import (  # noqa: E402
    load_lanelet2_map,
)

#: What a hand-written map or a RoadRunner export has in place of roadgen's
#: ``geoReference``: none at all, or an empty one.
GEO_REFERENCES = {
    "missing": "",
    "empty": "<geoReference></geoReference>",
    "empty CDATA": "<geoReference><![CDATA[]]></geoReference>",
}


@pytest.fixture(params=sorted(GEO_REFERENCES))
def xodr(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Path:
    """A two-lane road from (100, 50) to (200, 50) with no usable
    geoReference, in a map cache of its own."""
    monkeypatch.setenv(CACHE_ROOT_ENV, str(tmp_path / "maps"))
    m = roadgen.Map()
    m.add_road(
        start=(100.0, 50.0, 0.0),
        end=(200.0, 50.0, 0.0),
        lanes=[
            roadgen.Lane(width=3.5, direction="forward"),
            roadgen.Lane(width=3.5, direction="backward"),
        ],
    )
    path = tmp_path / "road.xodr"
    m.export_opendrive(str(path))
    text, count = re.subn(
        r"<geoReference>.*?</geoReference>",
        GEO_REFERENCES[request.param],
        path.read_text(encoding="utf-8"),
        flags=re.DOTALL,
    )
    assert count == 1
    path.write_text(text, encoding="utf-8")
    return path


@pytest.fixture
def map_manager() -> Iterator[MapManager]:
    MapManager.reset()
    yield MapManager.get_instance()
    MapManager.reset()


def test_the_converted_map_is_anchored_where_roadgen_placed_it(xodr: Path) -> None:
    origin, anchored_by = map_origin(lanelet2_from_opendrive(xodr), xodr)
    assert origin == NULL_ISLAND
    assert anchored_by == "roadgen's default for road.xodr"


def test_a_lanelet2_map_not_converted_from_it_still_needs_the_geo_reference(
    xodr: Path, tmp_path: Path
) -> None:
    """A Lanelet2 map given beside the OpenDRIVE (map.lanelet2_path) is
    placed by the geoReference: it is refused as it always was."""
    given = tmp_path / "given" / "lanelet2_map.osm"
    given.parent.mkdir()
    given.write_bytes(lanelet2_from_opendrive(xodr).read_bytes())
    with pytest.raises(ValueError, match="geoReference"):
        map_origin(given, xodr)


def test_map_manager_reads_the_converted_map(
    xodr: Path, map_manager: MapManager
) -> None:
    map_manager.initialize(
        xodr_path=xodr,
        lanelet2_path=lanelet2_from_opendrive(xodr),
        projector_type=DERIVED_LANELET2_PROJECTION,
    )
    assert map_manager.geo_origin == NULL_ISLAND
    assert map_manager.mgrs_offset == pytest.approx((0.0, 0.0))
    lanelets = list(map_manager.lanelet_map.laneletLayer)
    assert len(lanelets) == 2
    for ll in lanelets:
        xs = [p.x for p in ll.centerline]
        assert min(xs) == pytest.approx(100.0, abs=0.1)
        assert max(xs) == pytest.approx(200.0, abs=0.1)


def test_a_sweep_reads_the_converted_map(xodr: Path) -> None:
    """The loader a sweep reads the map with anchors it the same way."""
    lanelet_map = load_lanelet2_map(
        lanelet2_from_opendrive(xodr), xodr, DERIVED_LANELET2_PROJECTION
    )
    assert len(list(lanelet_map.laneletLayer)) == 2


def test_the_queue_starts_on_an_opendrive_only_map(
    xodr: Path, map_manager: MapManager
) -> None:  # map_manager: reset after the test
    """#3533: start() raised ValueError for the missing geoReference."""
    with patch("autoware_carla_scenario.scenario_queue.ScenarioRunner") as runner:
        runner.return_value._world = None
        ScenarioQueue(server=MagicMock(), xodr_path=xodr, map_name="custom").start()
    assert runner.return_value.lanelet2_path == lanelet2_from_opendrive(xodr)
    # start() resets the MapManager before initialising it: a new instance.
    started = MapManager.get_instance()
    assert started.geo_origin == NULL_ISLAND
    assert len(list(started.lanelet_map.laneletLayer)) == 2
