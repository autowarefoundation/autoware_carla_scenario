"""A route search reads the speed limit the ego starts under for its sweep's
relations.

With ``speed_limit``, each case of a match carries the lowest posted speed
limit (km/h) of the road the ego starts on, from its spawn along the route's
first segment to the first junction or the segment's end
(``scenario.route.speed_limit_kmh``).  A relation can then bound the ego's
initial speed case by case (``ve_ms * 3.6 <= scenario.route.speed_limit_kmh``)
instead of a first segment's ``speed_limit`` range dropping every slower road.

On the crossroads (``_route_maps``) the straight route runs W_IN1 (route s
-40 to 10), W_IN2 (10 to 60), the junction lanelet (60 to 80) and E_OUT1;
the first segment ends at the junction, s = 60.  The ego spawns at s = 5, on
W_IN1.  The limits below are made-up numbers.
"""

from __future__ import annotations

from typing import Any, Optional

import pytest
import yaml

from autoware_carla_scenario.authoring.models import RouteSearch, ScenarioDocument
from autoware_carla_scenario.authoring.validator import validate_document
from autoware_carla_scenario.route.frame import RouteFrame
from autoware_carla_scenario.route.model import SPEED_LIMIT_KEY, parse_route_search
from autoware_carla_scenario.route.positions import (
    route_anchor_s,
    start_speed_limit_kmh,
)
from autoware_carla_scenario.route.search import find_route_matches
from autoware_carla_scenario.sweeper.expand import (
    expand_sweep,
    find_placed_route_matches,
)

from . import _route_maps as rm

#: The junction lanelet the straight route takes, W to E.
JUNCTION = rm.J[("W", "E")]


def _straight(**route: Any) -> dict[str, Any]:
    return {
        "segments": [
            {"kind": "lane", "length": {"max": 60}},
            {"kind": "junction", "turn": "straight", "traffic_light": "yes"},
            {"kind": "lane", "length": {"max": 50}},
        ],
        "ego_spawn_s": 5.0,
        **route,
    }


def _road(limits: dict[int, Optional[str]]) -> tuple[Any, Any]:
    """The crossroads, each lanelet of *limits* tagged with its
    ``speed_limit`` (``None`` leaves it untagged)."""
    lanelet_map = rm.crossroads()
    for lanelet_id, limit in limits.items():
        if limit is not None:
            lanelet_map.laneletLayer[lanelet_id].attributes["speed_limit"] = limit
    return lanelet_map, rm.routing_graph(lanelet_map)


def _frame(road: tuple[Any, Any], **route: Any) -> RouteFrame:
    (match,) = find_route_matches(parse_route_search(_straight(**route)), *road)
    frame = RouteFrame(match, *road)
    assert [int(ll.id) for ll in frame.lanelets[:3]] == [rm.W_IN1, rm.W_IN2, JUNCTION]
    return frame


def _limit(road: tuple[Any, Any], spawn_s: float = 5.0, **kwargs: Any) -> Any:
    frame = _frame(road)
    return start_speed_limit_kmh(
        frame, spawn_s, route_anchor_s(frame, "segment:0:end"), **kwargs
    )


class TestTheSearch:
    def test_it_reads_the_flag(self) -> None:
        assert parse_route_search(_straight(speed_limit=True)).speed_limit
        assert not parse_route_search(_straight()).speed_limit
        with pytest.raises(ValueError, match="speed_limit"):
            parse_route_search(_straight(speed_limit="maybe"))

    def test_the_document_hands_it_to_the_search(self) -> None:
        route = RouteSearch.model_validate(_straight(speed_limit=True))
        assert parse_route_search(route.to_sweep_dict()).speed_limit
        plain = RouteSearch.model_validate(_straight()).to_sweep_dict()
        assert "speed_limit" not in plain


class TestTheLimit:
    def test_it_is_the_lowest_up_to_the_junction(self) -> None:
        # The junction's and the far road's lower limits are reached with
        # room to slow down: they bound nothing at the start.
        road = _road({rm.W_IN1: "50", rm.W_IN2: "30", JUNCTION: "20", rm.E_OUT1: "10"})
        assert _limit(road) == pytest.approx(30.0)

    def test_a_lanelet_behind_the_spawn_does_not_count(self) -> None:
        road = _road({rm.W_IN1: "20", rm.W_IN2: "40"})
        assert _limit(road, spawn_s=15.0) == pytest.approx(40.0)
        # A spawn on a lanelet's end is on the next one.
        assert _limit(road, spawn_s=10.0) == pytest.approx(40.0)

    def test_it_reads_a_tag_as_the_search_does(self) -> None:
        road = _road({rm.W_IN1: "60 km/h", rm.W_IN2: "45"})
        assert _limit(road) == pytest.approx(45.0)

    def test_an_untagged_lanelet_sets_no_bound(self) -> None:
        # As it holds any segment speed_limit range.
        road = _road({rm.W_IN1: None, rm.W_IN2: "30"})
        assert _limit(road) == pytest.approx(30.0)
        road = _road({rm.W_IN1: "not a number", rm.W_IN2: "30"})
        assert _limit(road) == pytest.approx(30.0)

    def test_a_stretch_with_no_tag_has_none(self) -> None:
        assert _limit(_road({JUNCTION: "20", rm.E_OUT1: "10"})) is None

    def test_a_spawn_beside_the_route_counts_its_own_lanelet(self) -> None:
        road = _road({rm.W_IN1: "50", rm.W_IN2: "50", rm.W_OUT_LANE1: "20"})
        assert _limit(road) == pytest.approx(50.0)
        assert _limit(road, spawn_lanelet_id=rm.W_OUT_LANE1) == pytest.approx(20.0)

    def test_a_spawn_past_the_first_segment_takes_its_own_lanelet(self) -> None:
        road = _road({rm.W_IN2: "50", JUNCTION: "20", rm.E_OUT1: "10"})
        assert _limit(road, spawn_s=70.0) == pytest.approx(20.0)


class TestEachCase:
    def test_a_placed_match_carries_it(self) -> None:
        road = _road({rm.W_IN1: "50", rm.W_IN2: "30", JUNCTION: "20"})
        spec = parse_route_search(_straight(speed_limit=True))
        (placed,) = find_placed_route_matches(spec, *road).placed
        assert placed.values[f"++{SPEED_LIMIT_KEY}"] == pytest.approx(30.0)

    def test_an_ego_spawned_beside_the_route_reads_its_own_lane(self) -> None:
        road = _road({rm.W_IN1: "50", rm.W_IN2: "50", rm.W_OUT_LANE1: "20"})
        spec = parse_route_search(_straight(speed_limit=True, ego_spawn_d_lane=-1))
        (placed,) = find_placed_route_matches(spec, *road).placed
        assert placed.spawn[0] == rm.W_OUT_LANE1
        assert placed.values[f"++{SPEED_LIMIT_KEY}"] == pytest.approx(20.0)

    def test_without_the_flag_none_does(self) -> None:
        road = _road({rm.W_IN1: "50"})
        (placed,) = find_placed_route_matches(
            parse_route_search(_straight()), *road
        ).placed
        assert not any(SPEED_LIMIT_KEY in key for key in placed.values)

    def test_a_match_with_no_posted_limit_is_skipped(self) -> None:
        road = _road({JUNCTION: "20"})
        spec = parse_route_search(_straight(speed_limit=True))
        assert find_placed_route_matches(spec, *road).placed == []
        # Without the flag it is kept, as the search keeps it.
        assert find_placed_route_matches(parse_route_search(_straight()), *road).placed

    def test_the_relations_bound_the_drawn_speed(self) -> None:
        road = _road({rm.W_IN1: "36", rm.W_IN2: "36"})

        def speeds(low: float, high: float) -> list[float]:
            found = expand_sweep(
                {
                    "route": _straight(speed_limit=True),
                    "constraints": {
                        "scenario.ve_ms": [
                            {"type": "uniform", "low": low, "high": high}
                        ]
                    },
                    "relations": [f"scenario.ve_ms * 3.6 <= {SPEED_LIMIT_KEY}"],
                    "samples": 4,
                },
                road[0],
            )
            return [
                float(o.split("=", 1)[1])
                for case in found
                for o in case
                if o.startswith("scenario.ve_ms=")
            ]

        kept = speeds(0.0, 20.0)
        assert len(kept) == 4
        assert max(kept) <= 10.0 + 1e-9
        with pytest.raises(ValueError, match="hold for none"):
            speeds(12.0, 20.0)

    def test_the_relations_drop_a_grid_speed_above_the_limit(self) -> None:
        road = _road({rm.W_IN1: "36", rm.W_IN2: "36"})
        found = expand_sweep(
            {
                "route": _straight(speed_limit=True),
                "constraints": {
                    "scenario.ve_ms": [{"type": "values", "values": [5.0, 15.0]}]
                },
                "relations": [f"scenario.ve_ms * 3.6 <= {SPEED_LIMIT_KEY}"],
            },
            road[0],
        )
        values = [o for case in found for o in case if o.startswith("scenario.ve_ms=")]
        assert [float(v.split("=", 1)[1]) for v in values] == [5.0]

    def test_it_leaves_the_draws_of_the_other_parameters_as_they_were(self) -> None:
        road = _road({rm.W_IN1: "50"})

        def drawn(**route: Any) -> list[str]:
            found = expand_sweep(
                {
                    "route": _straight(**route),
                    "constraints": {
                        "scenario.gap_m": [
                            {"type": "uniform", "low": 0.0, "high": 10.0}
                        ]
                    },
                    "samples": 3,
                },
                road[0],
            )
            return [
                o for case in found for o in case if o.startswith("scenario.gap_m=")
            ]

        assert drawn(speed_limit=True) == drawn()


#: A document whose ego starts at a drawn speed, bounded by the limit of the
#: road it starts on.
DOCUMENT = """
id: speed_limit_doc
title: An ego no faster than the road it starts on
parameters:
  - {name: ve_ms, default: 5, unit: m/s, min: 0, max: 20}
sweep:
  constraints:
    ve_ms: [{type: uniform, low: 0, high: 20}]
  relations:
    - "ve_ms * 3.6 <= scenario.route.speed_limit_kmh"
route:
  segments:
    - {kind: lane, length: {min: 60}}
  ego_spawn_s: 5
entities:
  - {id: ego, kind: ego, driven_by: autopilot, initial_speed_kmh: "${ve_ms * 3.6}"}
assertions:
  pass:
    - type: route_progress
      params: {value: -1.0, anchor: end}
  fail:
    - type: timeout
      params: {timeout_seconds: 60}
"""


class TestTheDocument:
    def _errors(self, **route: Any) -> list[str]:
        raw = yaml.safe_load(DOCUMENT)
        raw["route"].update(route)
        report = validate_document(ScenarioDocument.model_validate(raw))
        return [
            f"{i.path}: {i.message}" for i in report.issues if i.severity == "error"
        ]

    def test_a_relation_reads_it_where_the_route_measures_it(self) -> None:
        assert self._errors(speed_limit=True) == []

    def test_without_the_flag_it_is_no_parameter(self) -> None:
        (error,) = self._errors()
        assert error.startswith("sweep.relations[0]:")
        assert SPEED_LIMIT_KEY in error
