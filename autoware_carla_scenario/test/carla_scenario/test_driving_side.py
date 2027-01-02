"""A map's driving side, read off its Lanelet2 map (route/geometry.py,
``shared_bound_traffic_side``; route/active.py, ``map_driving_side``)."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Iterator
from unittest.mock import patch

# autoware_lanelet2_extension_python must be imported before lanelet2.
import autoware_lanelet2_extension_python.projection  # noqa: F401
import pytest
from lanelet2.core import AttributeMap, Lanelet, LaneletMap, LineString3d, Point3d

from autoware_carla_scenario.route.active import map_driving_side
from autoware_carla_scenario.route.geometry import shared_bound_traffic_side
from autoware_carla_scenario.traffic_side import TrafficSide

_DATA = Path(__file__).parents[3] / "data"


def _lines() -> list[LineString3d]:
    """Four parallel lines northward, at x = 0, 3.5, 7 and 10.5."""
    lines = []
    for k in range(4):
        x = 3.5 * k
        lines.append(
            LineString3d(
                100 + k,
                [Point3d(10 * k + 1, x, 0.0, 0.0), Point3d(10 * k + 2, x, 50.0, 0.0)],
            )
        )
    return lines


def _map(*lanelets: tuple[int, int, str]) -> LaneletMap:
    """A map of *lanelets*, each ``(left line, right line, subtype)`` of
    :func:`_lines`: northbound when the left line is west of the right one,
    else southbound, its lines inverted."""
    lines = _lines()
    lanelet_map = LaneletMap()
    for k, (left, right, subtype) in enumerate(lanelets):
        lanelet = Lanelet(
            1000 + k,
            lines[left] if left < right else lines[left].invert(),
            lines[right] if left < right else lines[right].invert(),
            AttributeMap({"type": "lanelet", "subtype": subtype}),
        )
        lanelet_map.add(lanelet)
    return lanelet_map


def test_the_bound_two_way_lanes_share_says_the_side() -> None:
    # Northbound between lines 1 and 2, southbound between 1 and 0: each has
    # line 1 on its left, so traffic keeps right, opposite traffic on the left.
    assert shared_bound_traffic_side(_map((1, 2, "road"), (1, 0, "road"))) == "left"
    # Northbound between 0 and 1, southbound between 2 and 1: line 1 is each
    # one's right, so traffic keeps left, opposite traffic on the right.
    assert shared_bound_traffic_side(_map((0, 1, "road"), (2, 1, "road"))) == "right"


def test_a_one_way_road_or_no_road_says_nothing() -> None:
    # Two northbound lanes: line 1 is one's right and the other's left.
    assert shared_bound_traffic_side(_map((0, 1, "road"), (1, 2, "road"))) is None
    # Crosswalks are no road's lanes.
    walks = _map((0, 1, "crosswalk"), (2, 1, "crosswalk"))
    assert shared_bound_traffic_side(walks) is None
    # As many bounds each way: line 1 the rights of two, line 2 the lefts.
    even = _map((0, 1, "road"), (2, 1, "road"), (2, 3, "road"))
    assert shared_bound_traffic_side(even) is None


@pytest.fixture
def no_map_side() -> Iterator[None]:
    with patch(
        "autoware_carla_scenario.route.active.map_traffic_side", return_value=None
    ):
        yield


def test_a_map_that_does_not_say_keeps_right(no_map_side: None) -> None:
    assert map_driving_side() is TrafficSide.LEFT
    assert map_driving_side().opendrive_rule == "RHT"


def test_the_fixture_map_agrees_with_its_opendrive() -> None:
    """nishishinjuku keeps left, as every road's ``rule`` of its OpenDRIVE
    says."""
    from autoware_carla_scenario.sweeper.map_loader import load_lanelet2_map

    lanelet_map = load_lanelet2_map(
        _DATA / "nishishinjuku.osm", _DATA / "nishishinjuku_carla.xodr"
    )
    rules = {
        road.get("rule") for road in _xodr_roads(_DATA / "nishishinjuku_carla.xodr")
    }
    assert rules == {"LHT"}
    assert shared_bound_traffic_side(lanelet_map) == TrafficSide.RIGHT.value


def _xodr_roads(path: Path) -> list[ET.Element]:
    """The ``<road>`` elements of the OpenDRIVE at *path*."""
    return list(ET.parse(path).getroot().iter("road"))


def test_a_right_hand_opendrive_converted_by_roadgen_keeps_right(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An OpenDRIVE whose roads keep right (no ``rule``, or ``RHT``) keeps
    right on the Lanelet2 map roadgen converts it to."""
    pytest.importorskip("roadgen")
    from autoware_carla_scenario.coordinate.projection import LOCAL_XY
    from autoware_carla_scenario.maps.cache import CACHE_ROOT_ENV
    from autoware_carla_scenario.maps.derived_lanelet2 import lanelet2_from_opendrive
    from autoware_carla_scenario.sweeper.map_loader import load_lanelet2_map

    monkeypatch.setenv(CACHE_ROOT_ENV, str(tmp_path / "maps"))
    xodr = Path(__file__).parents[1] / "data" / "two_way_street" / "two_way_street.xodr"
    assert {road.get("rule") for road in _xodr_roads(xodr)} <= {None, "RHT"}
    lanelet_map = load_lanelet2_map(lanelet2_from_opendrive(xodr), None, LOCAL_XY)
    assert shared_bound_traffic_side(lanelet_map) == TrafficSide.LEFT.value
