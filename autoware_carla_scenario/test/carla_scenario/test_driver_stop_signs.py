"""The stop lines no traffic light governs, as the driver policy is told them.

:func:`~autoware_carla_scenario.route.geometry.unsignalled_stop_lines` picks
them from a Lanelet2 map read as Autoware reads one, and
:mod:`~autoware_carla_scenario.driver.stop_signs` writes them into the map set
in the policy's ``local`` frame.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("lanelet2")

# autoware_lanelet2_extension_python must be imported before lanelet2.
import autoware_lanelet2_extension_python.projection  # noqa: E402,F401
import lanelet2.core  # noqa: E402
import lanelet2.io  # noqa: E402
import lanelet2.projection  # noqa: E402

from autoware_carla_scenario.driver.hdmap_files import STOP_LINES_FILE  # noqa: E402
from autoware_carla_scenario.driver.stop_signs import (  # noqa: E402
    STOP_LINES_VERSION,
    stop_lines_document,
    write_stop_lines,
)
from autoware_carla_scenario.route.geometry import unsignalled_stop_lines  # noqa: E402

_ORIGIN = lanelet2.io.Origin(35.0, 139.0)

# One lane each, 50 m long and 3.5 m wide, 20 m apart; what each carries.
SIGN, MARKING, AREA, LIGHT, LONE, WESTBOUND = 1, 2, 3, 4, 5, 6
#: The stop line's x on each lane (m).
LINE_X = {
    SIGN: 40.0,
    MARKING: 30.0,
    AREA: 25.0,
    LIGHT: 35.0,
    LONE: 20.0,
    WESTBOUND: 10.0,
}


class _Osm:
    """An OSM document in the making, its points in metres about the origin."""

    def __init__(self) -> None:
        self._projector = lanelet2.projection.LocalCartesianProjector(_ORIGIN)
        self.nodes: list[str] = []
        self.ways: list[str] = []
        self.relations: list[str] = []
        self._next = 1000

    def _id(self) -> int:
        self._next += 1
        return self._next

    def way(self, points: list[tuple[float, float]], **tags: str) -> int:
        refs = []
        for x, y in points:
            gps = self._projector.reverse(lanelet2.core.BasicPoint3d(x, y, 0.0))
            node = self._id()
            self.nodes.append(
                f'<node id="{node}" lat="{gps.lat:.12f}" lon="{gps.lon:.12f}"/>'
            )
            refs.append(f'<nd ref="{node}"/>')
        way = self._id()
        self.ways.append(f'<way id="{way}">{"".join(refs)}{_tags(tags)}</way>')
        return way

    def relation(self, members: list[tuple[str, str, int]], **tags: str) -> int:
        relation = self._id()
        body = "".join(
            f'<member type="{kind}" role="{role}" ref="{ref}"/>'
            for kind, role, ref in members
        )
        self.relations.append(
            f'<relation id="{relation}">{body}{_tags(tags)}</relation>'
        )
        return relation

    def write(self, path: Path) -> Path:
        path.write_text(
            '<?xml version="1.0"?>\n<osm version="0.6" generator="test">\n'
            + "\n".join(self.nodes + self.ways + self.relations)
            + "\n</osm>\n",
            encoding="utf-8",
        )
        return path


def _tags(tags: dict[str, str]) -> str:
    return "".join(f'<tag k="{k}" v="{v}"/>' for k, v in tags.items())


def _lane(osm: _Osm, y: float, elements: list[int], westbound: bool = False) -> int:
    xs = (50.0, 0.0) if westbound else (0.0, 50.0)
    side = -1.75 if westbound else 1.75
    left = osm.way(
        [(xs[0], y + side), (xs[1], y + side)], type="line_thin", subtype="solid"
    )
    right = osm.way(
        [(xs[0], y - side), (xs[1], y - side)], type="line_thin", subtype="solid"
    )
    members = [("way", "left", left), ("way", "right", right)]
    members += [("relation", "regulatory_element", e) for e in elements]
    return osm.relation(
        members, type="lanelet", subtype="road", location="urban", one_way="yes"
    )


def _stop_line(osm: _Osm, kind: int) -> int:
    y = 20.0 * (kind - 1)
    x = LINE_X[kind]
    return osm.way([(x, y - 1.75), (x, y + 1.75)], type="stop_line")


@pytest.fixture(scope="module")
def lanelet_map(tmp_path_factory: pytest.TempPathFactory) -> Any:
    osm = _Osm()
    sign_face = osm.way(
        [(41.0, -3.0), (41.5, -3.0)], type="traffic_sign", subtype="stop_sign"
    )
    sign = osm.relation(
        [("way", "refers", sign_face), ("way", "ref_line", _stop_line(osm, SIGN))],
        type="regulatory_element",
        subtype="traffic_sign",
    )
    _lane(osm, 0.0, [sign])
    marking = osm.relation(
        [("way", "refers", _stop_line(osm, MARKING))],
        type="regulatory_element",
        subtype="road_marking",
    )
    _lane(osm, 20.0, [marking])
    area_polygon = osm.way(
        [(26.0, 38.0), (35.0, 38.0), (35.0, 42.0), (26.0, 42.0), (26.0, 38.0)],
        type="detection_area",
        area="yes",
    )
    area = osm.relation(
        [("way", "refers", area_polygon), ("way", "ref_line", _stop_line(osm, AREA))],
        type="regulatory_element",
        subtype="detection_area",
    )
    _lane(osm, 40.0, [area])
    lamp = osm.way(
        [(36.0, 57.0), (36.0, 57.5)], type="traffic_light", subtype="red_yellow_green"
    )
    light = osm.relation(
        [("way", "refers", lamp), ("way", "ref_line", _stop_line(osm, LIGHT))],
        type="regulatory_element",
        subtype="traffic_light",
    )
    _lane(osm, 60.0, [light])
    _stop_line(osm, LONE)  # nothing refers to it
    _lane(osm, 80.0, [])
    west_face = osm.way(
        [(9.0, 103.0), (8.5, 103.0)], type="traffic_sign", subtype="stop_sign"
    )
    west = osm.relation(
        [("way", "refers", west_face), ("way", "ref_line", _stop_line(osm, WESTBOUND))],
        type="regulatory_element",
        subtype="traffic_sign",
    )
    _lane(osm, 100.0, [west], westbound=True)
    path = osm.write(tmp_path_factory.mktemp("stop_signs") / "lanelet2_map.osm")
    return lanelet2.io.load(
        str(path), lanelet2.projection.LocalCartesianProjector(_ORIGIN)
    )


def _features(lanelet_map: Any) -> Any:
    from autoware_carla_scenario.route.geometry import MapFeatures
    from autoware_carla_scenario.sweeper.constraints import create_routing_graph

    return MapFeatures(lanelet_map, create_routing_graph(lanelet_map))


def _by_x(lines: list[Any]) -> dict[float, Any]:
    return {
        round(sum(p[0] for p in line.points) / len(line.points), 1): line
        for line in lines
    }


def test_a_stop_sign_and_a_road_marking_count(lanelet_map: Any) -> None:
    lines = _by_x(unsignalled_stop_lines(_features(lanelet_map)))
    assert set(lines) == {LINE_X[SIGN], LINE_X[MARKING], LINE_X[WESTBOUND]}
    for kind in (SIGN, MARKING):
        assert lines[LINE_X[kind]].heading_rad == pytest.approx(0.0, abs=1e-3)


def test_a_light_s_line_a_detection_area_s_and_a_lone_line_do_not(
    lanelet_map: Any,
) -> None:
    """A detection area's line is stopped at only for an obstacle in the
    area, which the policy is not told of (#3776)."""
    xs = _by_x(unsignalled_stop_lines(_features(lanelet_map)))
    assert LINE_X[LIGHT] not in xs
    assert LINE_X[AREA] not in xs
    assert LINE_X[LONE] not in xs


def test_the_heading_is_the_way_the_lane_runs(lanelet_map: Any) -> None:
    line = _by_x(unsignalled_stop_lines(_features(lanelet_map)))[LINE_X[WESTBOUND]]
    assert abs(math.remainder(line.heading_rad - math.pi, 2 * math.pi)) < 1e-3


def test_a_junction_s_stop_sign_counts_at_its_entry_only() -> None:
    from . import _route_maps as rm

    lines = unsignalled_stop_lines(_features(rm.crossroads(junction_stop_x=-10.0)))
    assert [line.element_id for line in lines] == [rm.STOP_SIGN]
    # The S approach runs north.
    assert lines[0].heading_rad == pytest.approx(math.pi / 2, abs=1e-3)
    assert unsignalled_stop_lines(_features(rm.crossroads())) == []


def test_the_file_is_in_the_local_frame(lanelet_map: Any, tmp_path: Path) -> None:
    written = write_stop_lines(tmp_path, _features(lanelet_map), (100.0, -200.0))
    document = json.loads((tmp_path / STOP_LINES_FILE).read_text(encoding="utf-8"))
    assert document["version"] == STOP_LINES_VERSION
    assert document["frame"] == "local"
    assert len(document["stop_lines"]) == len(written) == 3
    for line, record in zip(written, document["stop_lines"]):
        assert record["element_id"] == line.element_id
        assert record["line_id"] == line.line_id
        assert record["heading_rad"] == line.heading_rad
        assert record["points"] == [[x - 100.0, y + 200.0] for x, y in line.points]


def test_a_map_without_any_writes_an_empty_file(tmp_path: Path) -> None:
    assert stop_lines_document([], (0.0, 0.0))["stop_lines"] == []
    from . import _route_maps as rm

    assert write_stop_lines(tmp_path, _features(rm.crossroads()), (0.0, 0.0)) == []
    document = json.loads((tmp_path / STOP_LINES_FILE).read_text(encoding="utf-8"))
    assert document["stop_lines"] == []


def test_without_a_loaded_map_the_run_goes_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from autoware_carla_scenario.coordinate.map_manager import MapManager
    from autoware_carla_scenario.entity import carla_driver_entity

    class _Unloaded:
        @property
        def features(self) -> Any:
            raise RuntimeError(
                "MapManager is not initialized. Call initialize() first."
            )

    monkeypatch.setattr(
        MapManager, "get_instance", classmethod(lambda cls: _Unloaded())
    )
    with caplog.at_level(logging.WARNING):
        carla_driver_entity._write_stop_lines(tmp_path)
    assert not (tmp_path / STOP_LINES_FILE).exists()
    assert "stops at no stop sign" in caplog.text
