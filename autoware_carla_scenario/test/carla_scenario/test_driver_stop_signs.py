"""The stop lines no traffic light governs, as the driver policy is told them.

:func:`~autoware_carla_scenario.route.geometry.unsignalled_stop_lines` picks
them from a Lanelet2 map read as Autoware reads one, each with its kind and
the lanelets it lies across, and :mod:`~autoware_carla_scenario.driver.stop_signs`
writes them into the map set in the policy's ``local`` frame, listed in its
manifest.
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

from autoware_carla_scenario.driver.hdmap_files import (  # noqa: E402
    MANIFEST_FILE,
    STOP_LINES_FILE,
)
from autoware_carla_scenario.driver.stop_signs import (  # noqa: E402
    STOP_LINES_VERSION,
    stop_lines_document,
    stop_lines_key,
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


def test_a_stop_sign_a_road_marking_and_a_detection_area_are_listed(
    lanelet_map: Any,
) -> None:
    """Each with its kind: the policy stops at the first two only (#3776)."""
    lines = _by_x(unsignalled_stop_lines(_features(lanelet_map)))
    assert {x: line.kind for x, line in lines.items()} == {
        LINE_X[SIGN]: "stop_sign",
        LINE_X[MARKING]: "road_marking",
        LINE_X[AREA]: "detection_area",
        LINE_X[WESTBOUND]: "stop_sign",
    }


def test_a_light_s_line_and_a_lone_line_are_not(lanelet_map: Any) -> None:
    xs = _by_x(unsignalled_stop_lines(_features(lanelet_map)))
    assert LINE_X[LIGHT] not in xs
    assert LINE_X[LONE] not in xs


def test_each_line_names_the_lanelet_it_lies_across(lanelet_map: Any) -> None:
    """With where on it, its outline and the way it runs there: the policy
    stops a route on that lanelet, not one beside it."""
    lines = _by_x(unsignalled_stop_lines(_features(lanelet_map)))
    (sign,) = lines[LINE_X[SIGN]].lanelets
    assert sign.s == pytest.approx(LINE_X[SIGN], abs=0.05)
    assert sign.heading_rad == pytest.approx(0.0, abs=1e-3)
    xs = [x for x, _ in sign.outline]
    ys = [y for _, y in sign.outline]
    assert (min(xs), max(xs)) == pytest.approx((0.0, 50.0), abs=0.05)
    assert (min(ys), max(ys)) == pytest.approx((-1.75, 1.75), abs=0.05)
    (west,) = lines[LINE_X[WESTBOUND]].lanelets
    assert abs(math.remainder(west.heading_rad - math.pi, 2 * math.pi)) < 1e-3
    assert west.s == pytest.approx(50.0 - LINE_X[WESTBOUND], abs=0.05)


def test_a_junction_s_stop_sign_counts_at_its_entry_only() -> None:
    from . import _route_maps as rm

    lines = unsignalled_stop_lines(_features(rm.crossroads(junction_stop_x=-10.0)))
    assert [line.element_id for line in lines] == [rm.STOP_SIGN]
    # Across the S approach's ways through, each running north where it lies.
    (line,) = lines
    assert len(line.lanelets) > 1
    for lanelet in line.lanelets:
        assert abs(lanelet.heading_rad - math.pi / 2) < math.radians(10.0)
    assert unsignalled_stop_lines(_features(rm.crossroads())) == []


def _manifest(directory: Path) -> Path:
    path = directory / MANIFEST_FILE
    path.write_text(json.dumps({"map_id": "m", "formats": {}}), encoding="utf-8")
    return path


def test_the_file_is_in_the_local_frame_and_listed_in_the_manifest(
    lanelet_map: Any, tmp_path: Path
) -> None:
    manifest = _manifest(tmp_path)
    features = _features(lanelet_map)
    assert write_stop_lines(tmp_path, features, (100.0, -200.0), "abc")
    document = json.loads((tmp_path / STOP_LINES_FILE).read_text(encoding="utf-8"))
    key = stop_lines_key("abc", (100.0, -200.0))
    assert document["version"] == STOP_LINES_VERSION
    assert document["frame"] == "local"
    assert document["key"] == key
    lines = unsignalled_stop_lines(features)
    assert len(document["stop_lines"]) == len(lines) == 4
    for line, entry in zip(lines, document["stop_lines"]):
        assert entry["kind"] == line.kind
        assert entry["element_id"] == line.element_id
        assert entry["line_id"] == line.line_id
        assert entry["points"] == [[x - 100.0, y + 200.0] for x, y in line.points]
        (lanelet,) = line.lanelets
        assert entry["lanelets"] == [
            {
                "id": lanelet.lanelet_id,
                "s": lanelet.s,
                "outline": [[x - 100.0, y + 200.0] for x, y in lanelet.outline],
                "heading_rad": lanelet.heading_rad,
            }
        ]
    listed = json.loads(manifest.read_text(encoding="utf-8"))
    assert listed["stop_lines"] == {
        "path": STOP_LINES_FILE,
        "version": STOP_LINES_VERSION,
        "key": key,
    }
    assert listed["map_id"] == "m"


def test_it_is_written_only_when_the_map_or_offset_changed(
    lanelet_map: Any, tmp_path: Path
) -> None:
    manifest = _manifest(tmp_path)
    features = _features(lanelet_map)
    assert write_stop_lines(tmp_path, features, (0.0, 0.0), "abc")
    stamp = (tmp_path / STOP_LINES_FILE).stat().st_mtime_ns
    listed = manifest.stat().st_mtime_ns
    assert not write_stop_lines(tmp_path, features, (0.0, 0.0), "abc")
    assert (tmp_path / STOP_LINES_FILE).stat().st_mtime_ns == stamp
    assert manifest.stat().st_mtime_ns == listed
    assert write_stop_lines(tmp_path, features, (1.0, 0.0), "abc")
    assert write_stop_lines(tmp_path, features, (1.0, 0.0), "abd")
    # A file of another version is written again.
    held = json.loads((tmp_path / STOP_LINES_FILE).read_text(encoding="utf-8"))
    held["version"] = 1
    (tmp_path / STOP_LINES_FILE).write_text(json.dumps(held), encoding="utf-8")
    assert write_stop_lines(tmp_path, features, (1.0, 0.0), "abd")


def test_a_map_without_any_writes_an_empty_file(tmp_path: Path) -> None:
    assert stop_lines_document([], (0.0, 0.0), "k")["stop_lines"] == []
    from . import _route_maps as rm

    assert write_stop_lines(tmp_path, _features(rm.crossroads()), (0.0, 0.0), "k")
    document = json.loads((tmp_path / STOP_LINES_FILE).read_text(encoding="utf-8"))
    assert document["stop_lines"] == []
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
        carla_driver_entity._write_stop_lines(tmp_path)
    assert not (tmp_path / STOP_LINES_FILE).exists()
    assert "stops at no stop sign" in caplog.text


def test_the_stl_driver_policy_reads_what_is_written(
    lanelet_map: Any, tmp_path: Path
) -> None:
    """The contract end to end: the file listed in the manifest, read by the
    policy, gives the lines a route along each lane crosses, with their kinds;
    the lane beside gives none."""
    np = pytest.importorskip("numpy")
    policy = pytest.importorskip("stl_driver.policy")

    _manifest(tmp_path)
    offset = (100.0, -200.0)
    write_stop_lines(tmp_path, _features(lanelet_map), offset, "abc")
    path = policy._stop_lines_file(tmp_path)
    assert path == tmp_path / STOP_LINES_FILE
    lines = policy._StopLines(path)

    def along(y: float, westbound: bool = False) -> list[tuple[float, str]]:
        xs = np.linspace(50.0, 0.0, 51) if westbound else np.linspace(0.0, 50.0, 51)
        route = np.stack([xs - offset[0], np.full_like(xs, y - offset[1])], axis=1)
        return [
            (round(c["position"][0] + offset[0], 1), c["kind"])
            for c in lines.crossings(route)
        ]

    assert along(0.0) == [(LINE_X[SIGN], "stop_sign")]
    assert along(20.0) == [(LINE_X[MARKING], "road_marking")]
    assert along(40.0) == [(LINE_X[AREA], "detection_area")]
    assert along(60.0) == []
    assert along(100.0, westbound=True) == [(LINE_X[WESTBOUND], "stop_sign")]
    # Eastbound on the westbound lane: against the way it runs.
    assert along(100.0) == []
