"""A relation keeps a drawn distance within the road a case's route found.

Each case of a route match holds where each of its segments ends,
``scenario.route.segment_ends`` (metres from the route's start), and a
relation reads one element of it, ``scenario.route.segment_ends[0]``
(#4551): a draw is kept within that case's road, case by case, instead of a
route condition every draw must fit.  On the crossroads (``_route_maps``)
the first segment of a straight route is the road before the junction.
"""

from __future__ import annotations

from typing import Any

import pytest
import yaml

from autoware_carla_scenario.authoring.models import ScenarioDocument
from autoware_carla_scenario.authoring.validator import validate_document
from autoware_carla_scenario.route.model import SEGMENT_ENDS_KEY, parse_route_search
from autoware_carla_scenario.route.search import find_route_matches
from autoware_carla_scenario.sweeper.expand import expand_sweep

from . import _route_maps as rm

FIRST_END = f"{SEGMENT_ENDS_KEY}[0]"


def _straight() -> dict[str, Any]:
    return {
        "segments": [
            {"kind": "lane", "length": {"max": 60}},
            {"kind": "junction", "turn": "straight", "traffic_light": "yes"},
            {"kind": "lane", "length": {"max": 50}},
        ],
        "ego_spawn_s": 5.0,
    }


@pytest.fixture(scope="module")
def road() -> tuple[Any, Any]:
    lanelet_map = rm.crossroads()
    return lanelet_map, rm.routing_graph(lanelet_map)


def _first_end(road: tuple[Any, Any]) -> float:
    (match,) = find_route_matches(parse_route_search(_straight()), *road)
    return float(match.to_config()["segment_ends"][0])


def test_the_draws_are_kept_within_each_case_s_road(road: tuple[Any, Any]) -> None:
    end = _first_end(road)

    def gaps(relation: str) -> list[float]:
        found = expand_sweep(
            {
                "route": _straight(),
                "constraints": {
                    "scenario.gap_m": [{"type": "uniform", "low": 0.0, "high": 200.0}]
                },
                "relations": [relation],
                "samples": 8,
            },
            road[0],
        )
        return [
            float(o.split("=", 1)[1])
            for case in found
            for o in case
            if o.startswith("scenario.gap_m=")
        ]

    kept = gaps(f"scenario.gap_m + 10 <= {FIRST_END}")
    assert len(kept) == 8
    assert max(kept) <= end - 10 + 1e-9
    with pytest.raises(ValueError, match="hold for none"):
        gaps(f"scenario.gap_m >= {FIRST_END} + 200")


#: A document that draws a gap within the road before the junction.
DOCUMENT = """
id: segment_ends_doc
title: A gap within the road before the junction
parameters:
  - {name: gap_m, default: 20, unit: m, min: 0, max: 200}
sweep:
  constraints:
    gap_m: [{type: uniform, low: 0, high: 200}]
  relations:
    - "gap_m + 10 <= scenario.route.segment_ends[0]"
route:
  segments:
    - {kind: lane, length: {min: 20}}
    - {kind: junction, turn: straight}
    - {kind: lane, length: {min: 15}}
  ego_spawn_s: 5
entities:
  - {id: ego, kind: ego, driven_by: autopilot, initial_speed_kmh: 20}
assertions:
  pass:
    - type: route_progress
      params: {value: -1.0, anchor: end}
  fail:
    - type: timeout
      params: {timeout_seconds: 60}
"""


def _errors(relation: str) -> list[str]:
    raw = yaml.safe_load(DOCUMENT)
    raw["sweep"]["relations"] = [relation]
    report = validate_document(ScenarioDocument.model_validate(raw))
    return [f"{i.path}: {i.message}" for i in report.issues if i.severity == "error"]


def test_a_document_s_relation_reads_where_a_segment_ends() -> None:
    assert _errors("gap_m + 10 <= scenario.route.segment_ends[0]") == []
    assert (
        _errors(
            "gap_m <= scenario.route.segment_ends[2] - scenario.route.segment_ends[1]"
        )
        == []
    )


def test_a_segment_the_route_does_not_have_is_no_parameter() -> None:
    (error,) = _errors("gap_m + 10 <= scenario.route.segment_ends[3]")
    assert error.startswith("sweep.relations[0]:")
    assert "scenario.route.segment_ends[3]" in error
