"""Which regulatory elements a CARLA light shows (utils/light_binding.py, maps/trace.py)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pytest

from autoware_carla_scenario.maps.cache import CACHE_ROOT_ENV
from autoware_carla_scenario.utils.light_binding import (
    LightBinding,
    traced_elements,
)
from autoware_carla_scenario.utils.light_lanes import LightLanes

_DATA = Path(__file__).parents[3] / "data"
_NISHISHINJUKU = _DATA / "nishishinjuku.osm"
_NISHISHINJUKU_XODR = _DATA / "nishishinjuku_carla.xodr"


def _lanes() -> LightLanes:
    """Two lanelets one after the other, northward: 1 (y 0..30) then 2
    (y 30..40), which carries elements 55 and 77."""
    outlines = (
        np.array([(0.0, 0.0), (0.0, 30.0), (3.0, 30.0), (3.0, 0.0)]),
        np.array([(0.0, 30.0), (0.0, 40.0), (3.0, 40.0), (3.0, 30.0)]),
    )
    return LightLanes(
        ids=(1, 2),
        outlines=outlines,
        boxes=np.array([[*o.min(axis=0), *o.max(axis=0)] for o in outlines]),
        lengths={1: 30.0, 2: 10.0},
        elements={1: (), 2: (55, 77)},
        successors={1: (2,), 2: ()},
    )


class TestEligible:
    _point = np.array([1.5, 10.0])

    def test_the_lanes_alone_give_every_element_ahead(self) -> None:
        binding = LightBinding(_lanes())
        assert binding.lane_elements("9", self._point) == [55, 77]
        assert binding.signals_of(55) is None

    def test_a_traced_light_shows_only_its_own_elements(self) -> None:
        binding = LightBinding(_lanes(), traced={"9": frozenset({77})})
        assert binding.lane_elements("9", self._point) == [77]
        # A light the trace knows as no light's shows none.
        sign = LightBinding(_lanes(), traced={"9": frozenset()})
        assert sign.lane_elements("9", self._point) == []
        # One the trace does not know is matched by the lanes.
        assert binding.lane_elements("8", self._point) == [55, 77]

    def test_a_named_controller_keeps_its_light(self) -> None:
        binding = LightBinding(
            _lanes(), named={55: ("9",)}, owners={"9": frozenset({"55"})}
        )
        assert binding.lane_elements("9", self._point) == [55]
        assert binding.signals_of(55) == ("9",)

    def test_the_trace_comes_before_the_name(self) -> None:
        binding = LightBinding(
            _lanes(),
            traced={"3": frozenset({55})},
            named={55: ("9",)},
            by_trace={55: ("3",)},
        )
        assert binding.signals_of(55) == ("3",)


class _Trace:
    """A roadgen trace answering from a table."""

    def __init__(self, answers: dict[str, list[dict[str, Any]]]) -> None:
        self._answers = answers

    def translate(self, fmt: str, element: str, to: str) -> list[dict[str, Any]]:
        assert (fmt, to) == ("opendrive", "lanelet2")
        if element == "signal:bad":
            raise ValueError("unreadable")
        return self._answers.get(element, [])


def _answer(ref: str, via: Any = None) -> dict[str, Any]:
    return {"ref": ref, "ir": "object/1", "rel": "exact", "role": None, "via": via}


@pytest.fixture(scope="module")
def nishishinjuku() -> Any:
    from autoware_carla_scenario.sweeper.map_loader import load_lanelet2_map

    return load_lanelet2_map(_NISHISHINJUKU, _NISHISHINJUKU_XODR)


def test_traced_elements_by_linestring_and_element(nishishinjuku: Any) -> None:
    lights = [
        element
        for element in nishishinjuku.regulatoryElementLayer
        if "subtype" in element.attributes
        and element.attributes["subtype"] == "traffic_light"
    ]
    element = lights[0]
    linestring = int(element.trafficLights[0].id)
    referring = {
        int(e.id) for e in lights if linestring in {int(s.id) for s in e.trafficLights}
    }
    sign = next(
        int(e.id)
        for e in nishishinjuku.regulatoryElementLayer
        if "subtype" not in e.attributes or e.attributes["subtype"] != "traffic_light"
    )
    trace = _Trace(
        {
            "signal:1": [_answer(f"linestring:{linestring}")],
            "signal:2": [_answer(f"regulatory_element:{int(element.id)}")],
            # A sign's signal: an element, but no traffic light's.
            "signal:3": [_answer(f"regulatory_element:{sign}")],
            # Only a neighbour's answer: not the signal's own.
            "signal:4": [_answer(f"linestring:{linestring}", via="lane/1/0")],
        }
    )
    traced = traced_elements(trace, nishishinjuku, ["1", "2", "3", "4", "5", "bad"])
    assert traced == {
        "1": frozenset(referring),
        "2": frozenset({int(element.id)}),
        "3": frozenset(),
    }


@pytest.fixture
def own_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv(CACHE_ROOT_ENV, str(tmp_path / "maps"))
    yield


def test_a_named_map_has_no_trace(own_cache: None) -> None:
    from autoware_carla_scenario.maps.trace import map_trace

    assert map_trace(_NISHISHINJUKU, _NISHISHINJUKU_XODR) is None


def test_a_derived_opendrive_is_traced_to_the_lanelet2_map(
    own_cache: None, nishishinjuku: Any
) -> None:
    """roadgen's conversion keeps its trace: every light of the OpenDRIVE is
    bound to the traffic light elements that refer to the light it became,
    by the trace alone -- the converted map names no controller after one."""
    pytest.importorskip("roadgen")
    from autoware_carla_scenario.maps.derived_opendrive import (
        opendrive_from_lanelet2,
    )
    from autoware_carla_scenario.maps.road_network import open_road_network
    from autoware_carla_scenario.maps.trace import map_trace
    from autoware_carla_scenario.utils.light_binding import light_binding

    xodr = opendrive_from_lanelet2(_NISHISHINJUKU, "NishishinjukuMap")
    assert xodr.with_name(xodr.name + ".trace.json").is_file()
    trace = map_trace(_NISHISHINJUKU, xodr)
    assert trace is not None
    network = open_road_network(xodr)
    binding = light_binding(nishishinjuku, network, trace)
    assert not binding.named
    assert binding.by_trace
    for element in nishishinjuku.regulatoryElementLayer:
        if int(element.id) not in binding.by_trace:
            continue
        assert element.attributes["subtype"] == "traffic_light"
    # Every light signal of the OpenDRIVE is known to the trace.
    assert set(binding.traced) == {
        str(signal.get("id")) for signal in network.root.iter("signal")
    }
    # The Lanelet2 map's half of the trace is read once.
    assert map_trace(_NISHISHINJUKU, xodr) is not None


def test_a_derived_lanelet2_map_is_traced_to_its_opendrive(own_cache: None) -> None:
    """The map set roadgen converts an OpenDRIVE into holds its trace; an
    OpenDRIVE it was not converted from has none."""
    pytest.importorskip("roadgen")
    from autoware_carla_scenario.maps.derived_lanelet2 import lanelet2_from_opendrive
    from autoware_carla_scenario.maps.trace import map_trace

    xodr = Path(__file__).parents[1] / "data" / "two_way_street" / "two_way_street.xodr"
    lanelet2_path = lanelet2_from_opendrive(xodr)
    trace = map_trace(lanelet2_path, xodr)
    assert trace is not None
    assert set(trace.formats()) == {"opendrive", "lanelet2"}
    assert map_trace(lanelet2_path, _NISHISHINJUKU_XODR) is None
