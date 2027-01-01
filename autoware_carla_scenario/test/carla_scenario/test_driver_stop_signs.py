"""The stop lines no traffic light governs, as the driver policy reads them.

:func:`~autoware_carla_scenario.route.geometry.unsignalled_stop_lines` picks
them from a Lanelet2 map read as Autoware reads one, each with its kind and
the lanelets it lies across.  The STL driver policy, which cannot depend on
this package, reads them off the map set's Lanelet2 map with a port of it
(``stl_driver.stop_lines``): the two must list the same lines, kinds and
lanelets, at the same places, on every map here.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("lanelet2")

# autoware_lanelet2_extension_python must be imported before lanelet2.
import autoware_lanelet2_extension_python.projection  # noqa: E402,F401
import lanelet2.core  # noqa: E402
import lanelet2.io  # noqa: E402
import lanelet2.projection  # noqa: E402

from autoware_carla_scenario.coordinate.projection import AUTOWARE_PARSER  # noqa: E402
from autoware_carla_scenario.route.geometry import unsignalled_stop_lines  # noqa: E402

_DATA = Path(__file__).resolve().parents[3] / "data"
_TEST_DATA = Path(__file__).resolve().parents[1] / "data"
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
            # Its local_x / local_y too: the frame the policy reads a map in.
            self.nodes.append(
                f'<node id="{node}" lat="{gps.lat:.12f}" lon="{gps.lon:.12f}">'
                f'<tag k="local_x" v="{x!r}"/><tag k="local_y" v="{y!r}"/></node>'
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
def lanelet_map_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A lane each with a stop sign's, a road marking's, a detection area's
    and a traffic light's line, one with a line nothing refers to, and a
    westbound one with a stop sign's."""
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
    return osm.write(tmp_path_factory.mktemp("stop_signs") / "lanelet2_map.osm")


@pytest.fixture(scope="module")
def lanelet_map(lanelet_map_path: Path) -> Any:
    return lanelet2.io.load(
        str(lanelet_map_path), lanelet2.projection.LocalCartesianProjector(_ORIGIN)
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


def test_a_stop_sign_s_and_a_road_marking_s_lines_are_listed(
    lanelet_map: Any,
) -> None:
    """Each with its kind: the lines the policy stops at (#3776)."""
    lines = _by_x(unsignalled_stop_lines(_features(lanelet_map)))
    assert {x: line.kind for x, line in lines.items()} == {
        LINE_X[SIGN]: "stop_sign",
        LINE_X[MARKING]: "road_marking",
        LINE_X[WESTBOUND]: "stop_sign",
    }


def test_a_light_s_a_detection_area_s_and_a_lone_line_are_not(
    lanelet_map: Any,
) -> None:
    xs = _by_x(unsignalled_stop_lines(_features(lanelet_map)))
    assert LINE_X[LIGHT] not in xs
    assert LINE_X[AREA] not in xs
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


# -- the policy's port -----------------------------------------------------------


def _in_local_frame(path: Path) -> list[Any]:
    """:func:`unsignalled_stop_lines` of the Lanelet2 map at *path*, read in
    its ``local_x`` / ``local_y`` frame, as the policy reads a map set's."""
    from autoware_carla_scenario.sweeper.constraints import create_routing_graph

    lanelet_map = lanelet2.io.load(
        str(path),
        lanelet2.projection.LocalCartesianProjector(_ORIGIN),
        parser=AUTOWARE_PARSER,
    )
    return unsignalled_stop_lines(_features_of(lanelet_map, create_routing_graph))


def _features_of(lanelet_map: Any, create_routing_graph: Any) -> Any:
    from autoware_carla_scenario.route.geometry import MapFeatures

    return MapFeatures(lanelet_map, create_routing_graph(lanelet_map))


def _written(lanelet_map: Any, path: Path) -> Path:
    """*lanelet_map*, built in memory, written to *path* with each point's
    ``local_x`` / ``local_y``."""
    for lanelet in list(lanelet_map.laneletLayer):
        for element in lanelet.regulatoryElements:
            if not lanelet_map.regulatoryElementLayer.exists(element.id):
                lanelet_map.add(element)
    lanelet2.io.write(
        str(path), lanelet_map, lanelet2.projection.LocalCartesianProjector(_ORIGIN)
    )
    xy = {int(p.id): (float(p.x), float(p.y)) for p in lanelet_map.pointLayer}
    tree = ET.parse(path)
    for node in tree.getroot().iter("node"):
        x, y = xy[int(node.get("id", "0"))]
        ET.SubElement(node, "tag", k="local_x", v=repr(x))
        ET.SubElement(node, "tag", k="local_y", v=repr(y))
    tree.write(path, encoding="utf-8", xml_declaration=True)
    return path


#: The lane :func:`_pocket_crossroads` adds beside the S approach.
_S_BESIDE = 20_000_000


def _pocket_crossroads() -> Any:
    """The crossroads with its stop sign (``junction_stop_x``), and the S
    approach a left-turn pocket: ``S_IN`` tagged ``turn_direction=left``,
    abreast of an untagged lane added to its right -- an approach lane, not a
    junction lanelet (#3083)."""
    from lanelet2.core import AttributeMap, Lanelet, LineString3d, Point3d

    from . import _route_maps as rm

    lanelet_map = rm.crossroads(junction_stop_x=-10.0)
    pocket = lanelet_map.laneletLayer[rm.S_IN]
    outer = LineString3d(
        _S_BESIDE + 1,
        [
            Point3d(_S_BESIDE + 2, 7.0, -110.0, 0.0),
            Point3d(_S_BESIDE + 3, 7.0, -10.0, 0.0),
        ],
        AttributeMap({"type": "line_thin", "subtype": "dashed"}),
    )
    road = {"type": "lanelet", "subtype": "road", "location": "urban"}
    lanelet_map.add(
        Lanelet(
            _S_BESIDE,
            pocket.rightBound,
            outer,
            AttributeMap({**road, "one_way": "yes"}),
        )
    )
    pocket.attributes["turn_direction"] = "left"
    return lanelet_map


def _maps(tmp_path: Path, name: str, lanelet_map_path: Path) -> Path:
    from . import _route_maps as rm

    if name == "pocket":
        return _written(_pocket_crossroads(), tmp_path / "map.osm")
    if name == "lanes":
        return lanelet_map_path
    if name == "junction_stop_sign":
        return _written(rm.crossroads(junction_stop_x=-10.0), tmp_path / "map.osm")
    if name == "crossroads":
        return _written(rm.crossroads(), tmp_path / "map.osm")
    if name == "two_way_street":
        return _TEST_DATA / "two_way_street" / "lanelet2_map.osm"
    return _DATA / "nishishinjuku.osm"


#: How near (m, rad) the policy's places must be the framework's.
_TOLERANCE = 1e-6


def _flat(points: Any) -> list[float]:
    return [float(v) for point in points for v in point]


_MAP_NAMES = [
    "lanes",
    "junction_stop_sign",
    "crossroads",
    "pocket",
    "two_way_street",
    "nishishinjuku",
]


@pytest.mark.parametrize("name", _MAP_NAMES)
def test_the_policy_reads_the_lines_the_stop_line_index_lists(
    name: str, tmp_path: Path, lanelet_map_path: Path
) -> None:
    """The port in stl_driver and the framework's index agree: the same
    lines, of the same kinds and elements, across the same lanelets, at the
    same places -- so a fix to one that is not made to the other fails here."""
    policy_lines = pytest.importorskip("stl_driver.stop_lines").unsignalled_stop_lines
    path = _maps(tmp_path, name, lanelet_map_path)
    theirs = _in_local_frame(path)
    ours = policy_lines(path)
    assert [(line.line_id, line.element_id, line.kind) for line in ours] == [
        (line.line_id, line.element_id, line.kind) for line in theirs
    ]
    for mine, line in zip(ours, theirs):
        assert [lanelet.lanelet_id for lanelet in mine.lanelets] == [
            lanelet.lanelet_id for lanelet in line.lanelets
        ]
        assert _flat(mine.points) == pytest.approx(_flat(line.points), abs=_TOLERANCE)
        for a, b in zip(mine.lanelets, line.lanelets):
            assert a.s == pytest.approx(b.s, abs=_TOLERANCE)
            assert (
                abs(math.remainder(a.heading_rad - b.heading_rad, math.tau))
                < _TOLERANCE
            )
            assert _flat(a.outline) == pytest.approx(_flat(b.outline), abs=_TOLERANCE)
    if name in ("lanes", "junction_stop_sign", "pocket", "nishishinjuku"):
        assert ours, "a map with stop signs or markings lists some"


@pytest.mark.parametrize("name", _MAP_NAMES)
def test_the_policy_reads_the_junction_lanelets_the_framework_does(
    name: str, tmp_path: Path, lanelet_map_path: Path
) -> None:
    """The port of the junction rule in stl_driver
    (``stop_lines._Graph.is_junction``) and the framework's
    (:func:`~autoware_carla_scenario.lanelet_junction.is_junction_lanelet`)
    read the same lanelets in a junction: a turn pocket and the flare leading
    into it are before it in both (#3083)."""
    stop_lines = pytest.importorskip("stl_driver.stop_lines")
    from stl_driver.lanelet2_osm import read_osm

    from autoware_carla_scenario.lanelet_junction import is_junction_lanelet
    from autoware_carla_scenario.sweeper.constraints import create_routing_graph

    path = _maps(tmp_path, name, lanelet_map_path)
    graph = stop_lines._Graph(stop_lines._Map(read_osm(str(path))).lanelets)
    lanelet_map = lanelet2.io.load(
        str(path),
        lanelet2.projection.LocalCartesianProjector(_ORIGIN),
        parser=AUTOWARE_PARSER,
    )
    routing_graph = create_routing_graph(lanelet_map)
    ours = {view.id: graph.is_junction(view) for view in graph.vertices}
    theirs = {
        key: is_junction_lanelet(lanelet_map.laneletLayer[key], routing_graph)
        for key in ours
    }
    assert ours == theirs
    if name == "pocket":
        from . import _route_maps as rm

        assert "turn_direction" in lanelet_map.laneletLayer[rm.S_IN].attributes
        assert not ours[rm.S_IN]
        assert ours[rm.J[("S", "N")]]
    if name == "nishishinjuku":
        assert not any(ours[key] for key in (3002108, 3002122, 3002162, 3002021))


def test_the_stl_driver_policy_stops_a_route_at_them(lanelet_map_path: Path) -> None:
    """End to end: the policy, given the map, finds the lines a route along
    each lane crosses, with their kinds; the lane beside gives none."""
    np = pytest.importorskip("numpy")
    policy = pytest.importorskip("stl_driver.policy")

    lines = policy._stop_lines_of(str(lanelet_map_path))

    def along(y: float, westbound: bool = False) -> list[tuple[float, str]]:
        xs = np.linspace(50.0, 0.0, 51) if westbound else np.linspace(0.0, 50.0, 51)
        route = np.stack([xs, np.full_like(xs, y)], axis=1)
        return [(round(c["position"][0], 1), c["kind"]) for c in lines.crossings(route)]

    assert along(0.0) == [(LINE_X[SIGN], "stop_sign")]
    assert along(20.0) == [(LINE_X[MARKING], "road_marking")]
    assert along(40.0) == []
    assert along(60.0) == []
    assert along(100.0, westbound=True) == [(LINE_X[WESTBOUND], "stop_sign")]
    # Eastbound on the westbound lane: against the way it runs.
    assert along(100.0) == []


def test_the_driver_set_has_the_lines_of_the_runs_own_map(tmp_path: Path) -> None:
    """Without ``driver.lanelet2_path`` the set holds the run's map, moved into
    ``local``: the policy reads the lines the run's map has, where they are
    -- what a run used to write as ``stop_lines.json``, the run's lines less
    its MGRS offset -- not those of a map converted from the OpenDRIVE."""
    policy_lines = pytest.importorskip("stl_driver.stop_lines").unsignalled_stop_lines
    from autoware_carla_scenario.coordinate.map_manager import MapManager
    from autoware_carla_scenario.driver.hdmap_export import MAP_FORMATS, export_map
    from autoware_carla_scenario.entity.carla_driver_entity import (
        _driver_lanelet2_path,
        _given_map_offset,
    )

    MapManager.reset()
    mm = MapManager.get_instance()
    mm.initialize(_DATA / "nishishinjuku_carla.xodr", _DATA / "nishishinjuku.osm")
    try:
        lanelet2_path = _driver_lanelet2_path(None)
        assert lanelet2_path is not None
        offset = _given_map_offset(lanelet2_path)
        assert offset is not None
        map_id = export_map(
            (_DATA / "nishishinjuku_carla.xodr").read_text(encoding="utf-8"),
            "NishishinjukuMap",
            tmp_path,
            ("lanelet2",),
            lanelet2_path=lanelet2_path,
            local_offset=offset,
        )
        ours = policy_lines(tmp_path / map_id / MAP_FORMATS["lanelet2"])
        theirs = unsignalled_stop_lines(mm.features)
        ox, oy = mm.mgrs_offset
    finally:
        mm._routing_graph = None
        mm._lanelet_map = None
        mm._road_network = None
        mm._geo_origin = None
        mm._mgrs_offset = None
        MapManager.reset()
    assert len(theirs) == 20
    assert [(line.line_id, line.kind) for line in ours] == [
        (line.line_id, line.kind) for line in theirs
    ]
    for mine, line in zip(ours, theirs):
        assert [lanelet.lanelet_id for lanelet in mine.lanelets] == [
            lanelet.lanelet_id for lanelet in line.lanelets
        ]
        # The map frame's lat/lon against the local tags: within a millimetre.
        local = [(x - ox, y - oy) for x, y in line.points]
        assert _flat(mine.points) == pytest.approx(_flat(local), abs=1e-3)
