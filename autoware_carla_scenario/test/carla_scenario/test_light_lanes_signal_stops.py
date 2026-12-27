"""A light's lanes come from its OpenDRIVE signal, as CARLA builds its trigger boxes (#4260).

roadgen writes a far-side head with the ``s`` and ``<validity>`` of the approach
it stops and its own place in ``<positionInertial>``; mini-carla puts such a
light's stop waypoint on the lane nearest the head.  Matched by that waypoint,
the light was never set, and the traffic waited at it.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pytest

from autoware_carla_scenario.maps.road_network import (
    OpenDriveNetwork,
    open_road_network,
)
from autoware_carla_scenario.utils import light_lanes
from autoware_carla_scenario.utils.light_lanes import (
    STOP_BOX_BEFORE_M,
    LightLanes,
    lights_of_element,
    signal_stops,
)

if TYPE_CHECKING:
    import lanelet2
    import typesafe_carla.carla as carla

_LANES = """
    <lanes>
      <laneSection s="0">
        <left>
          <lane id="1" type="driving"><width sOffset="0" a="3.5" b="0" c="0" d="0"/>
            <link><predecessor id="1"/></link></lane>
          <lane id="2" type="sidewalk"><width sOffset="0" a="2" b="0" c="0" d="0"/></lane>
        </left>
        <center><lane id="0" type="none"/></center>
        <right>
          <lane id="-1" type="driving"><width sOffset="0" a="3" b="0" c="0" d="0"/>
            <link><predecessor id="-1"/></link></lane>
        </right>
      </laneSection>
    </lanes>"""


def _road(
    road_id: str, x: float, length: float, rule: str, extra: str = "", link: str = ""
) -> str:
    junction = "5" if road_id == "2" else "-1"
    return f"""
  <road id="{road_id}" length="{length}" junction="{junction}" rule="{rule}">
    <link>{link}</link>
    <planView>
      <geometry s="0" x="{x}" y="0" hdg="0" length="{length}"><line/></geometry>
    </planView>{_LANES}
    <signals>{extra}</signals>
  </road>"""


def _network(
    tmp_path: Path, rule: str, road1: str = "", road2: str = "", length1: float = 50.0
) -> OpenDriveNetwork:
    xodr = (
        '<?xml version="1.0"?><OpenDRIVE><header revMajor="1" revMinor="6"/>'
        + _road("1", 0.0, length1, rule, road1)
        + _road(
            "2",
            length1,
            10.0,
            rule,
            road2,
            '<predecessor elementType="road" elementId="1" contactPoint="end"/>',
        )
        + "</OpenDRIVE>"
    )
    path = tmp_path / "map.xodr"
    path.write_text(xodr, encoding="utf-8")
    return open_road_network(path)


def _signal(signal_id: str, s: float, low: int, high: int) -> str:
    # The head far from its road, as roadgen writes one across the junction.
    return f"""
      <signal id="{signal_id}" s="{s}" t="-2" orientation="+" dynamic="yes" type="1000001">
        <validity fromLane="{low}" toLane="{high}"/>
        <positionInertial x="80" y="40" z="5" hdg="3.1"/>
      </signal>"""


def _close(points: Any, expected: list[tuple[float, float]]) -> None:
    assert [tuple(round(v, 6) for v in p[:2]) for p in points] == pytest.approx(
        expected
    )


def test_a_left_hand_lane_stops_before_s_and_a_sidewalk_does_not(
    tmp_path: Path,
) -> None:
    # Lane 1 drives along s on a left-hand road; lane 2 is a sidewalk.
    stops = signal_stops(_network(tmp_path, "LHT", _signal("7", 40.0, 1, 2)))
    # Lane 1's centre is 1.75 m left of the line: y -1.75 in CARLA's frame.
    _close(stops["7"], [(40.0 - STOP_BOX_BEFORE_M, -1.75)])


def test_a_right_hand_lane_is_stopped_on_its_own_side_of_s(tmp_path: Path) -> None:
    stops = signal_stops(_network(tmp_path, "RHT", _signal("7", 40.0, -1, 1)))
    # -1 drives along s; 1 against it, so its box is past s on the line.
    _close(
        stops["7"], [(40.0 - STOP_BOX_BEFORE_M, 1.5), (40.0 + STOP_BOX_BEFORE_M, -1.75)]
    )


def test_a_reference_on_a_junction_road_stops_the_lane_before_it(
    tmp_path: Path,
) -> None:
    reference = '<signalReference id="7" s="4" orientation="+"><validity fromLane="1" toLane="1"/></signalReference>'
    stops = signal_stops(_network(tmp_path, "LHT", _signal("7", 20.0, 1, 1), reference))
    # The signal itself, then road 2's lane 1 taken back to road 1's end.
    _close(stops["7"], [(17.0, -1.75), (50.0 - STOP_BOX_BEFORE_M, -1.75)])


def test_a_box_stays_on_its_lane_section(tmp_path: Path) -> None:
    stops = signal_stops(
        _network(tmp_path, "LHT", _signal("7", 1.0, 1, 1), length1=2.0)
    )
    _close(stops["7"], [(0.0, -1.75)])


def test_a_signal_without_validity_has_no_stops(tmp_path: Path) -> None:
    sign = '<signal id="8" s="10" t="2" orientation="+" type="206"/>'
    assert "8" not in signal_stops(_network(tmp_path, "LHT", sign))


def _square(x: float, y: float) -> np.ndarray:
    return np.array(
        [[x - 1, y - 1], [x + 1, y - 1], [x + 1, y + 1], [x - 1, y + 1]],
        dtype=np.float64,
    )


class _World:
    def __init__(self, actors: list[Any]) -> None:
        self._actors = actors

    def get_actors(self) -> Any:
        return SimpleNamespace(filter=lambda _pattern: list(self._actors))


def test_a_light_is_found_by_its_signal_lanes_not_its_stop_waypoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    network = _network(tmp_path, "LHT", _signal("7", 40.0, 1, 1))
    # Lanelet 1 (element 99) is where lane 1 is stopped: map frame (37, 1.75);
    # lanelet 2 (element 55) is under the head, where the waypoint is put.
    outlines = (_square(37.0, 1.75), _square(80.0, 40.0))
    boxes = np.array([[*o.min(0), *o.max(0)] for o in outlines], dtype=np.float64)
    lanes = LightLanes(
        (1, 2), outlines, boxes, {1: 2.0, 2: 2.0}, {1: (99,), 2: (55,)}, {1: (), 2: ()}
    )
    monkeypatch.setattr(light_lanes, "_lanes_of", lambda _map: lanes)
    waypoint = SimpleNamespace(
        transform=SimpleNamespace(location=SimpleNamespace(x=80.0, y=-40.0, z=0.0))
    )
    light = SimpleNamespace(
        get_opendrive_id=lambda: "7", get_stop_waypoints=lambda: [waypoint]
    )
    world = cast("carla.World", _World([light]))
    lanelet_map = cast("lanelet2.core.LaneletMap", None)

    assert lights_of_element(world, lanelet_map, (0.0, 0.0), 99, network) == [light]
    assert lights_of_element(world, lanelet_map, (0.0, 0.0), 55, network) == []
    # Without the network, the stop waypoint as before.
    assert lights_of_element(world, lanelet_map, (0.0, 0.0), 55) == [light]


def test_carla_maps_signals_stop_the_lanes_of_the_element_their_controller_is_named_after() -> (
    None
):
    """On a map whose controllers are named after the Lanelet2 elements
    (``Controller_TL_{id}``), the lanes each signal stops lead to that element
    nearly everywhere: the few that do not are junction roads with no road
    before them, where CARLA too builds the box in the junction."""
    import lanelet2

    from autoware_carla_scenario.coordinate.projection import load_lanelet2, map_origin
    from autoware_carla_scenario.utils.light_lanes import elements_ahead, light_lanes

    data = Path(__file__).resolve().parents[3] / "data"
    osm, xodr = data / "nishishinjuku.osm", data / "nishishinjuku_carla.xodr"
    (lat, lon, alt), _ = map_origin(osm, xodr)
    lanelet_map, projector, _ = load_lanelet2(osm, lanelet2.io.Origin(lat, lon, alt))
    origin = projector.forward(lanelet2.core.GPSPoint(lat, lon, alt))
    lanes = light_lanes(lanelet_map)
    network = open_road_network(xodr)
    stops = signal_stops(network)
    named: dict[str, set[int]] = {}
    for controller in network.root.iter("controller"):
        name = controller.get("name") or ""
        if name.startswith("Controller_TL_"):
            for control in controller.findall("control"):
                named.setdefault(str(control.get("signalId")), set()).add(
                    int(name[14:])
                )
    matched = 0
    for signal_id, elements in named.items():
        found: set[int] = set()
        for x, y, _z in stops.get(signal_id, ()):
            found |= set(elements_ahead(lanes, np.array([x + origin.x, origin.y - y])))
        matched += bool(found & elements)
    assert len(named) == 270
    assert matched == 257
