"""A route a lane of which is narrower than the ego cannot place it (#4295).

No vehicle wider than its lane is driven inside it: with the route search's
``ego_width_m`` (the ego's box on the server the cases run on, which whoever
expands reads there), a match on which a lane the ego drives in between its
spawn and its goal, outside junctions, is narrower is skipped -- by an
expansion and by a run that was not expanded alike, as both place the ego
with the same search (``find_placed_route_matches``), so the two count the
same list in the same order (``match_index``, #3835).  A run refuses an
``ego_width_m`` other than the width of its ``ego.vehicle_type`` on its
server.  The crossroads' lanes are 3.5 m wide.
"""

from __future__ import annotations

import logging

from types import SimpleNamespace
from typing import Any

import pytest

from autoware_carla_scenario.authoring.models import RouteSearch
from autoware_carla_scenario.declarative import DeclarativeScenario
from autoware_carla_scenario.route.frame import RouteFrame, ego_placement
from autoware_carla_scenario.route.model import parse_route_search
from autoware_carla_scenario.route.search import find_route_matches
from autoware_carla_scenario.sweeper.expand import find_placed_route_matches

from . import _route_maps as rm

#: The crossroads' lane width (m).
LANE_W = 3.5

_STRAIGHT = {
    "segments": [
        {"kind": "lane", "length": {"max": 60}},
        {"kind": "junction", "turn": "straight", "traffic_light": "yes"},
        {"kind": "lane", "length": {"max": 50}},
    ]
}
#: Any road the crossroads has: one lane segment, many matches.
_ANY_LANE = {"segments": [{"kind": "lane", "length": {"min": 10}}]}


@pytest.fixture(scope="module")
def road() -> tuple[Any, Any]:
    lanelet_map = rm.crossroads()
    return lanelet_map, rm.routing_graph(lanelet_map)


@pytest.fixture
def frame(road: tuple[Any, Any]) -> RouteFrame:
    (match,) = find_route_matches(parse_route_search(_STRAIGHT), *road)
    return RouteFrame(match, *road)


class TestTheSearch:
    def test_it_reads_the_width(self) -> None:
        spec = parse_route_search({**_STRAIGHT, "ego_width_m": 2.096})
        assert spec.ego_width_m == pytest.approx(2.096)

    def test_none_checks_no_width(self) -> None:
        assert parse_route_search(_STRAIGHT).ego_width_m is None

    @pytest.mark.parametrize(
        "bad", [0, -1.0, float("nan"), float("inf"), True, "", "x"]
    )
    def test_anything_but_a_width_is_refused(self, bad: Any) -> None:
        with pytest.raises(ValueError, match="ego_width_m"):
            parse_route_search({**_STRAIGHT, "ego_width_m": bad})

    def test_the_document_hands_it_to_the_search(self) -> None:
        """A run lays its route from the document's search: the width an
        expansion read (a ``sweep.route.ego_width_m`` override) is the one
        the run's search reads."""
        route = RouteSearch.model_validate({**_STRAIGHT, "ego_width_m": 2.096})
        spec = parse_route_search(route.to_sweep_dict())
        assert spec.ego_width_m == pytest.approx(2.096)
        assert (
            "ego_width_m" not in RouteSearch.model_validate(_STRAIGHT).to_sweep_dict()
        )

    def test_it_reads_the_length_as_it_reads_the_width(self) -> None:
        """``ego_length_m`` (how far short of a traffic light the route ends,
        :func:`~autoware_carla_scenario.route.stop_index.light_clearance_m`)
        is read, checked and handed on as ``ego_width_m`` is."""
        spec = parse_route_search({**_STRAIGHT, "ego_length_m": 8.184})
        assert spec.ego_length_m == pytest.approx(8.184)
        assert parse_route_search(_STRAIGHT).ego_length_m is None
        for bad in (0, -1.0, float("nan"), float("inf"), True, "", "x"):
            with pytest.raises(ValueError, match="ego_length_m"):
                parse_route_search({**_STRAIGHT, "ego_length_m": bad})
        route = RouteSearch.model_validate({**_STRAIGHT, "ego_length_m": 8.184})
        assert parse_route_search(route.to_sweep_dict()).ego_length_m == 8.184
        assert (
            "ego_length_m" not in RouteSearch.model_validate(_STRAIGHT).to_sweep_dict()
        )


class TestPlacing:
    def test_the_narrowest_lane_is_the_lane_width_outside_the_junction(
        self, frame: RouteFrame
    ) -> None:
        narrowest = frame.narrowest_lane(0.0, frame.length)
        assert narrowest is not None
        width, lanelet_id, _s = narrowest
        assert width == pytest.approx(LANE_W)
        assert not frame.features.is_junction(frame.map.laneletLayer[lanelet_id])

    def test_an_ego_as_wide_as_the_lane_is_placed(self, frame: RouteFrame) -> None:
        assert ego_placement(frame, 5.0, True, 10.0) == ego_placement(
            frame, 5.0, True, 10.0, ego_width_m=LANE_W - 1e-6
        )

    @pytest.mark.parametrize("goal", [True, False])
    def test_a_wider_ego_is_not(self, frame: RouteFrame, goal: bool) -> None:
        with pytest.raises(ValueError, match="narrower than the ego"):
            ego_placement(frame, 5.0, goal, 10.0, ego_width_m=LANE_W + 0.01)


class TestTheMatchesCounted:
    def test_a_width_every_lane_has_skips_nothing(self, road: tuple[Any, Any]) -> None:
        plain = find_placed_route_matches(parse_route_search(_ANY_LANE), *road)
        fits = find_placed_route_matches(
            parse_route_search({**_ANY_LANE, "ego_width_m": LANE_W - 0.01}), *road
        )
        assert [p.match for p in fits.placed] == [p.match for p in plain.placed]
        assert fits.skipped == plain.skipped

    def test_a_width_no_lane_has_skips_every_match(self, road: tuple[Any, Any]) -> None:
        plain = find_placed_route_matches(parse_route_search(_ANY_LANE), *road)
        wide = find_placed_route_matches(
            parse_route_search({**_ANY_LANE, "ego_width_m": LANE_W + 0.01}), *road
        )
        assert plain.placed
        assert wide.placed == []
        assert wide.skipped == plain.skipped + len(plain.placed)


class TestTheRunChecksIt:
    @staticmethod
    def _scenario(
        monkeypatch: pytest.MonkeyPatch, sizes: dict[str, tuple[float, float]]
    ) -> Any:
        from autoware_carla_scenario.entity import fit

        monkeypatch.setattr(fit, "blueprint_sizes", lambda world, names: dict(sizes))
        scenario = object.__new__(DeclarativeScenario)
        scenario.__dict__.update(
            ego_config=SimpleNamespace(vehicle_type="vehicle.mini.cooper"),
            _document=SimpleNamespace(id="doc"),
        )
        monkeypatch.setattr(DeclarativeScenario, "world", None, raising=False)
        return scenario

    def test_the_width_of_the_server_s_ego_is_taken(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        width = 2.0959999561309814
        scenario = self._scenario(monkeypatch, {"vehicle.mini.cooper": (4.552, width)})
        with caplog.at_level(
            logging.INFO, logger="autoware_carla_scenario.declarative"
        ):
            scenario._check_ego_width(width)
        assert [r.levelno for r in caplog.records] == [logging.INFO]

    def test_a_specified_ego_s_width_is_taken(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        # A specified ego (a 2.427 m bus) driven as the server's nearest
        # vehicle: the route holds the specified width, nothing is refused
        # (#4306).
        scenario = self._scenario(
            monkeypatch, {"vehicle.mini.cooper": (8.184, 2.0959999561309814)}
        )
        with caplog.at_level(
            logging.INFO, logger="autoware_carla_scenario.declarative"
        ):
            scenario._check_ego_width(2.427)
        assert [r.levelno for r in caplog.records] == [logging.INFO]

    def test_a_wider_vehicle_is_warned_of(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        scenario = self._scenario(monkeypatch, {"vehicle.mini.cooper": (8.184, 3.16)})
        with caplog.at_level(
            logging.INFO, logger="autoware_carla_scenario.declarative"
        ):
            scenario._check_ego_width(2.427)
        (record,) = caplog.records
        assert record.levelno == logging.WARNING
        assert "may leave a lane the route search kept" in record.getMessage()

    def test_a_server_without_the_ego_s_vehicle_is_warned_of(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        scenario = self._scenario(monkeypatch, {})
        with caplog.at_level(
            logging.INFO, logger="autoware_carla_scenario.declarative"
        ):
            scenario._check_ego_width(2.096)
        (record,) = caplog.records
        assert record.levelno == logging.WARNING
        assert "has no vehicle.mini.cooper" in record.getMessage()
