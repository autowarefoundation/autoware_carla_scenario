"""The OpenDRIVE map of a map that has only a Lanelet2 one (maps/derived_opendrive.py)."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from lxml import etree

from autoware_carla_scenario.maps.cache import CACHE_ROOT_ENV
from autoware_carla_scenario.maps.derived_opendrive import (
    derived_opendrive_dir,
    opendrive_from_lanelet2,
)
from autoware_carla_scenario.maps.opendrive import OpenDriveUnavailable
from autoware_carla_scenario.maps.road_network import OpenDriveNetwork
from autoware_carla_scenario.scenario_queue import ScenarioQueue
from autoware_carla_scenario.utils.traffic_light import signals_of_lanelet2_element

#: A light (way 10) two elements refer to, one (way 11) that only a crosswalk's
#: element does and that is not in the OpenDRIVE.
OSM = """<osm>
<relation id="100"><member type="way" role="refers" ref="10"/>
<member type="way" role="ref_line" ref="12"/>
<tag k="type" v="regulatory_element"/><tag k="subtype" v="traffic_light"/></relation>
<relation id="101"><member type="way" role="refers" ref="10"/>
<tag k="type" v="regulatory_element"/><tag k="subtype" v="traffic_light"/></relation>
<relation id="102"><member type="way" role="refers" ref="11"/>
<tag k="type" v="regulatory_element"/><tag k="subtype" v="traffic_light"/></relation>
</osm>"""

XODR = """<OpenDRIVE><header><geoReference><![CDATA[+proj=tmerc]]></geoReference></header>
<road id="1"><signals><signal id="7"/><signal id="8"/></signals></road></OpenDRIVE>"""


class _RoadMap:
    """What roadgen reads a Lanelet2 file as, as far as the conversion asks."""

    def read_warnings(self) -> list[str]:
        return ["a crosswalk is not read"]

    def export_opendrive(self, path: str) -> None:
        Path(path).write_text(XODR, encoding="utf-8")
        links = [{"ir": "object/10", "ref": "signal:7", "rel": "exact"}]
        Path(f"{path}.trace.json").write_text(json.dumps({"links": links}))

    def write_read_trace(self, path: str) -> None:
        links = [
            {"ir": "object/10", "ref": "linestring:10", "rel": "exact"},
            {"ir": "object/12", "ref": "linestring:12", "rel": "exact"},
            {"ir": "lane/1", "ref": "lanelet:1", "rel": "exact"},
        ]
        Path(path).write_text(json.dumps({"links": links}))


@pytest.fixture
def osm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A Lanelet2 file, in a map cache of its own."""
    monkeypatch.setenv(CACHE_ROOT_ENV, str(tmp_path / "maps"))
    path = tmp_path / "town.osm"
    path.write_text(OSM, encoding="utf-8")
    return path


@pytest.fixture
def reader(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """roadgen's ``read_lanelet2``, stood in for."""
    read = MagicMock(side_effect=lambda path: _RoadMap())
    module = types.SimpleNamespace(__version__="9.9.9", read_lanelet2=read)
    monkeypatch.setitem(sys.modules, "roadgen", module)
    return read


def _network(path: Path) -> OpenDriveNetwork:
    return OpenDriveNetwork(etree.parse(str(path)).getroot(), {})


def test_a_signal_names_the_elements_it_shows(osm: Path, reader: MagicMock) -> None:
    path = opendrive_from_lanelet2(osm)
    assert derived_opendrive_dir() in path.parents
    network = _network(path)
    assert signals_of_lanelet2_element(network, 100) == ("7",)
    assert signals_of_lanelet2_element(network, 101) == ("7",)
    # A light the map does not have is known not to be there, not looked for.
    assert signals_of_lanelet2_element(network, 102) == ()


def test_a_network_that_names_no_element_says_nothing() -> None:
    network = OpenDriveNetwork(etree.fromstring(XODR), {})
    assert signals_of_lanelet2_element(network, 100) is None


def test_a_controller_named_after_the_element_goes_first() -> None:
    text = XODR.replace(
        "</OpenDRIVE>",
        '<controller id="3" name="Controller_TL_100"><control signalId="8"/>'
        "</controller></OpenDRIVE>",
    )
    network = OpenDriveNetwork(etree.fromstring(text), {})
    assert signals_of_lanelet2_element(network, 100) == ("8",)


def test_a_map_is_converted_once_and_again_when_it_changes(
    osm: Path, reader: MagicMock
) -> None:
    first = opendrive_from_lanelet2(osm)
    assert opendrive_from_lanelet2(osm) == first
    assert reader.call_count == 1
    osm.write_text(OSM.replace("101", "103"), encoding="utf-8")
    assert opendrive_from_lanelet2(osm) != first
    assert reader.call_count == 2


def test_a_conversion_that_fails_leaves_nothing_behind(
    osm: Path, reader: MagicMock
) -> None:
    reader.side_effect = ValueError("the map crosses the equator")
    with pytest.raises(OpenDriveUnavailable, match=r"town\.osm.*crosses the equator"):
        opendrive_from_lanelet2(osm)
    assert list(derived_opendrive_dir().iterdir()) == []


@pytest.mark.parametrize("projection", ["local_xy", "local_cartesian"])
def test_a_projection_the_two_would_not_line_up_under_is_refused(
    osm: Path, reader: MagicMock, projection: str
) -> None:
    with pytest.raises(OpenDriveUnavailable, match=rf"{projection}.*map\.xodr_path"):
        opendrive_from_lanelet2(osm, projection)
    reader.assert_not_called()


@pytest.mark.parametrize(
    ("module", "message"),
    [
        (None, "needs roadgen"),
        (types.SimpleNamespace(__version__="0.48.0"), "0.48.0 does not read Lanelet2"),
    ],
)
def test_a_roadgen_that_cannot_is_named(
    osm: Path, monkeypatch: pytest.MonkeyPatch, module: object, message: str
) -> None:
    monkeypatch.setitem(sys.modules, "roadgen", module)
    with pytest.raises(OpenDriveUnavailable, match=message):
        opendrive_from_lanelet2(osm)


# -- The run --------------------------------------------------------------------


def _start(server: MagicMock, *, offered: bool, **kwargs: object) -> ScenarioQueue:
    with (
        patch("autoware_carla_scenario.scenario_queue.ScenarioRunner") as runner,
        patch("autoware_carla_scenario.scenario_queue.MapManager"),
    ):
        runner.return_value.offers_map.return_value = offered
        queue = ScenarioQueue(server=server, map_name="Town", **kwargs)  # type: ignore[arg-type]
        queue.start()
    return queue


def _server(backend: str = "mini_carla", reused: bool = False) -> MagicMock:
    server = MagicMock(backend=backend, reused=reused)
    server.host, server.port = "localhost", 2000
    return server


def test_a_lanelet2_only_map_is_converted_and_served(
    osm: Path, reader: MagicMock
) -> None:
    server = _server()
    queue = _start(server, offered=False, lanelet2_path=osm)
    xodr = opendrive_from_lanelet2(osm)
    server.serve_map.assert_called_once_with("Town", str(xodr))
    assert queue._xodr_path == xodr


def test_an_opendrive_read_off_carla_before_is_served_instead(
    osm: Path, reader: MagicMock, tmp_path: Path
) -> None:
    captured = tmp_path / "Town.xodr"
    captured.write_text(XODR, encoding="utf-8")
    server = _server()
    _start(server, offered=False, lanelet2_path=osm, opendrive_path=captured)
    server.serve_map.assert_called_once_with("Town", str(captured))
    reader.assert_not_called()


@pytest.mark.parametrize(
    ("backend", "reused", "offered"),
    [
        ("mini_carla", False, True),  # a CARLA town: its roads are its own
        ("mini_carla", True, False),  # cannot be given a map
        ("carla", False, False),  # its maps are its assets
    ],
)
def test_a_map_the_simulator_has_or_cannot_take_is_not_converted(
    osm: Path, reader: MagicMock, backend: str, reused: bool, offered: bool
) -> None:
    server = _server(backend, reused)
    _start(server, offered=offered, lanelet2_path=osm)
    server.serve_map.assert_not_called()
    reader.assert_not_called()


# -- With roadgen itself ----------------------------------------------------------


def test_the_fixture_map_keeps_every_light_of_its_roads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    roadgen = pytest.importorskip("roadgen")
    if not hasattr(roadgen, "read_lanelet2"):
        pytest.skip(f"roadgen {roadgen.__version__} does not read Lanelet2")
    monkeypatch.setenv(CACHE_ROOT_ENV, str(tmp_path))
    data = Path(__file__).resolve().parents[3] / "data" / "nishishinjuku.osm"
    network = _network(opendrive_from_lanelet2(data))
    # 1542's two lights, as the map's own OpenDRIVE names them.
    signals = signals_of_lanelet2_element(network, 1542)
    assert signals is not None
    names = {
        s.get("name") for s in network.root.iter("signal") if s.get("id") in signals
    }
    assert names == {"object/1788", "object/1790"}
