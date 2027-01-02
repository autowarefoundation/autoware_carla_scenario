"""A light's lanes come from its OpenDRIVE signal, as CARLA builds its trigger boxes (#4260).

roadgen writes a far-side head with the ``s`` and ``<validity>`` of the approach
it stops and its own place in ``<positionInertial>``; mini-carla puts such a
light's stop waypoint on the lane nearest the head.  Matched by that waypoint,
the light was never set, and the traffic waited at it.
"""

from __future__ import annotations

import zlib
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pytest

from autoware_carla_scenario.maps.road_network import (
    OpenDriveNetwork,
    open_road_network,
)
from autoware_carla_scenario.utils.light_binding import LightBinding
from autoware_carla_scenario.utils import light_lanes
from autoware_carla_scenario.utils.light_lanes import (
    STOP_BOX_BEFORE_M,
    LightLanes,
    lights_of_element,
    signal_stops,
)
from autoware_carla_scenario.utils.traffic_light import (
    owned_by_another_element,
    signal_elements,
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
    tmp_path: Path,
    rule: str,
    road1: str = "",
    road2: str = "",
    length1: float = 50.0,
    controllers: str = "",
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
        + controllers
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


def test_a_successor_without_a_contact_point_is_left_by_its_start(
    tmp_path: Path,
) -> None:
    # Junction road 2 runs x 0 -> 10 and road 1 on from x 10 to 60.  On a
    # right-hand road lane 1 drives against s, so it comes from road 2's
    # successor, road 1, whose link leaves out contactPoint: road 1's start
    # is the end that touches, not its end 50 m away (#4595).
    road_2 = _road(
        "2",
        0.0,
        10.0,
        "RHT",
        _signal("7", 5.0, 1, 1),
        '<successor elementType="road" elementId="1"/>',
    ).replace('<predecessor id="1"/>', '<successor id="1"/>')
    xodr = (
        '<?xml version="1.0"?><OpenDRIVE><header revMajor="1" revMinor="6"/>'
        + road_2
        + _road("1", 10.0, 50.0, "RHT")
        + "</OpenDRIVE>"
    )
    path = tmp_path / "map.xodr"
    path.write_text(xodr, encoding="utf-8")

    stops = light_lanes.signal_stop_lanes(open_road_network(path))

    # Lane 1 of road 1 drives against s too: its box is STOP_BOX_BEFORE_M
    # past its start, before the junction.
    assert stops == {"7": (("1", 1, STOP_BOX_BEFORE_M),)}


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


# -- Another element's controller keeps its lights (#4346) -------------------


def _controller(name: str, *signal_ids: str) -> str:
    controls = "".join(f'<control signalId="{i}" type="0"/>' for i in signal_ids)
    # An id of its own, the same in every process (pytest-xdist collects
    # the parameters in each worker).
    number = zlib.crc32(name.encode()) % 10_000
    return f'<controller id="{number}" name="{name}">{controls}</controller>'


def _lane_light(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, controllers: str
) -> tuple[Any, OpenDriveNetwork, Any]:
    """Signal 7, whose lane leads to lanelet 1 (element 99), in a network with
    *controllers*; the world with its one light."""
    network = _network(
        tmp_path, "LHT", _signal("7", 40.0, 1, 1), controllers=controllers
    )
    outline = (_square(37.0, 1.75),)
    boxes = np.array([[*o.min(0), *o.max(0)] for o in outline], dtype=np.float64)
    lanes = LightLanes((1,), outline, boxes, {1: 2.0}, {1: (99,)}, {1: ()})
    monkeypatch.setattr(light_lanes, "_lanes_of", lambda _map: lanes)
    light = SimpleNamespace(get_opendrive_id=lambda: "7", get_stop_waypoints=lambda: [])
    return cast("carla.World", _World([light])), network, light


@pytest.mark.parametrize(
    ("controllers", "found"),
    [
        # A map without controllers: as before.
        ("", True),
        # A controller not named after an element is nobody's.
        (_controller("Controller_7", "7"), True),
        # The element's own controller: still its light.
        (_controller("Controller_TL_99", "7"), True),
        (
            _controller("Controller_TL_99", "7") + _controller("Controller_TL_55", "7"),
            True,
        ),
        # Another element's: that element's light, not 99's.
        (_controller("Controller_TL_55", "7"), False),
        # Another element's controller naming other signals leaves 7 alone.
        (_controller("Controller_TL_55", "8"), True),
    ],
    ids=["none", "unnamed", "own", "own-and-other", "other", "other-signal"],
)
def test_the_lane_match_leaves_out_another_element_s_lights(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    controllers: str,
    found: bool,
) -> None:
    world, network, light = _lane_light(tmp_path, monkeypatch, controllers)
    lanelet_map = cast("lanelet2.core.LaneletMap", None)
    expected = [light] if found else []
    assert lights_of_element(world, lanelet_map, (0.0, 0.0), 99, network) == expected


def test_signal_elements_reads_the_controllers_named_after_elements(
    tmp_path: Path,
) -> None:
    network = _network(
        tmp_path,
        "LHT",
        controllers=_controller("Controller_TL_1", "7", "8")
        + _controller("Controller_TL_2", "8")
        + _controller("Controller_9", "9"),
    )
    elements = signal_elements(network)
    assert elements == {"7": frozenset({"1"}), "8": frozenset({"1", "2"})}
    assert owned_by_another_element(elements, "7", 2)
    assert not owned_by_another_element(elements, "7", 1)
    assert not owned_by_another_element(elements, "8", 2)
    assert not owned_by_another_element(elements, 9, 2)
    assert signal_elements(_network(tmp_path, "LHT")) == {}


def _fixture() -> tuple[Any, tuple[float, float], OpenDriveNetwork]:
    """nishishinjuku as a run reads it: the Lanelet2 map, its offset from
    CARLA's frame and the OpenDRIVE network."""
    import lanelet2

    from autoware_carla_scenario.coordinate.projection import load_lanelet2, map_origin

    data = Path(__file__).resolve().parents[3] / "data"
    osm, xodr = data / "nishishinjuku.osm", data / "nishishinjuku_carla.xodr"
    (lat, lon, alt), _ = map_origin(osm, xodr)
    lanelet_map, projector, _ = load_lanelet2(osm, lanelet2.io.Origin(lat, lon, alt))
    origin = projector.forward(lanelet2.core.GPSPoint(lat, lon, alt))
    return lanelet_map, (origin.x, origin.y), open_road_network(xodr)


@pytest.fixture(scope="module")
def nishishinjuku() -> tuple[Any, tuple[float, float], OpenDriveNetwork]:
    return _fixture()


def _signal_lights(network: OpenDriveNetwork) -> list[Any]:
    """One CARLA light per ``<signal>`` of *network*, with no stop waypoint."""
    return [
        SimpleNamespace(
            id=1000 + k,
            get_opendrive_id=lambda signal_id=signal.get("id"): signal_id,
            get_stop_waypoints=lambda: [],
        )
        for k, signal in enumerate(network.root.iter("signal"))
    ]


def test_an_element_without_a_controller_takes_no_light_of_another_s(
    nishishinjuku: tuple[Any, tuple[float, float], OpenDriveNetwork],
) -> None:
    """3002234 and 3002235 have no ``Controller_TL_*``.  The lanes of
    signals 234-236 (``Controller_TL_3002261``) and 237
    (``Controller_TL_3002262``) are clamped to the start of junction roads
    736-739, inside lanelet 3013032, whose lanes lead on to theirs: matched
    by those lanes, they took 3002261's and 3002262's lights (#4346)."""
    from unittest.mock import patch

    from autoware_carla_scenario.coordinate import traffic_light

    lanelet_map, offset, network = nishishinjuku
    world = cast("carla.World", _World(_signal_lights(network)))
    manager = SimpleNamespace(
        road_network=network, lanelet_map=lanelet_map, mgrs_offset=offset
    )

    def signals(element: int) -> list[int]:
        found = traffic_light.find_traffic_lights_for_lanelet2_id(world, element)
        return sorted(int(light.get_opendrive_id()) for light in found)

    with patch.object(traffic_light.MapManager, "get_instance", return_value=manager):
        assert signals(3002234) == []
        assert signals(3002235) == []
        # Their controllers' elements keep them.
        assert signals(3002261) == [234, 235, 236]
        assert signals(3002262) == [237]
        # No element without a controller of its own takes a controlled light.
        elements = signal_elements(network)
        named = {c.get("name") for c in network.root.iter("controller")}
        for ids in light_lanes.light_lanes(lanelet_map).elements.values():
            for element in ids:
                if f"Controller_TL_{element}" not in named:
                    taken = [s for s in signals(element) if str(s) in elements]
                    assert taken == [], element


def test_a_t4_scene_lights_no_element_with_another_s_light(
    nishishinjuku: tuple[Any, tuple[float, float], OpenDriveNetwork],
) -> None:
    """A run's T4Scene: 3002234 and 3002235 show no light (#4346), and
    3002261 and 3002262 still show their controllers'."""
    from autoware_carla_scenario.t4_scene import convert

    lanelet_map, (ox, oy), network = nishishinjuku
    actors = _signal_lights(network)
    loaded = convert.map_of(lanelet_map, "fixture", network)
    log = SimpleNamespace(
        lights=[
            {"id": a.id, "opendrive_id": a.get_opendrive_id(), "stops": []}
            for a in actors
        ]
    )
    frame = convert._MapFrame(np.array([ox, oy, 0.0]))
    lights = convert._element_lights(cast(Any, log), loaded, frame)
    signal_of = {a.id: a.get_opendrive_id() for a in actors}
    assert 3002234 not in lights
    assert 3002235 not in lights
    assert signal_of[lights[3002261]] == "234"
    assert signal_of[lights[3002262]] == "237"


def test_a_t4_scene_on_a_map_without_controllers_is_unchanged(
    tmp_path: Path,
) -> None:
    """The lane match of a T4Scene, on a synthetic map whose signal 7 stops
    lanelet 1 (element 99): no controller, the light is 99's; another
    element's controller, it is not."""
    from autoware_carla_scenario.t4_scene import convert

    outline = (_square(37.0, 1.75),)
    boxes = np.array([[*o.min(0), *o.max(0)] for o in outline], dtype=np.float64)
    lanes = LightLanes((1,), outline, boxes, {1: 2.0}, {1: (99,)}, {1: ()})
    log = SimpleNamespace(lights=[{"id": 5, "opendrive_id": "7", "stops": []}])
    frame = convert._MapFrame(np.zeros(3))
    for controllers, expected in (
        ("", {99: 5}),
        (_controller("Controller_TL_99", "7"), {99: 5}),
        (_controller("Controller_TL_55", "7"), {}),
    ):
        network = _network(
            tmp_path, "LHT", _signal("7", 40.0, 1, 1), controllers=controllers
        )
        loaded = convert._Map(
            cast(Any, None),
            "",
            LightBinding(
                lanes, stops=signal_stops(network), owners=signal_elements(network)
            ),
        )
        assert convert._element_lights(cast(Any, log), loaded, frame) == expected
