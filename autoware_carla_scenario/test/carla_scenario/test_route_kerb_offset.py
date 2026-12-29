"""A route search measures the kerb for its sweep's relations.

With ``kerb_offset``, each case of a match carries the kerb's largest
distance from the route's centreline over the route's first segment, from
the ego's spawn to the segment's end (``scenario.route.kerb_offset_m``): the
kerb a ``roadside`` pose finds, so a relation can say how far across the ego
has to move to pass a vehicle stopped at the kerb.  On the crossroads
(``_route_maps``) the route runs along y = -1.75 with a lane beside it, whose
outer edge, y = -7, is the kerb on the right: 5.25 m from the route.
"""

from __future__ import annotations

from typing import Any

import pytest
import yaml

from autoware_carla_scenario import MapPose
from autoware_carla_scenario.authoring.models import RouteSearch, ScenarioDocument
from autoware_carla_scenario.authoring.validator import validate_document
from autoware_carla_scenario.route.frame import RouteFrame
from autoware_carla_scenario.route.model import KERB_OFFSET_KEY, parse_route_search
from autoware_carla_scenario.route.positions import (
    kerb_offset_m,
    resolve_route_pose,
    route_anchor_s,
)
from autoware_carla_scenario.route.search import find_route_matches
from autoware_carla_scenario.sweeper.expand import (
    expand_sweep,
    find_placed_route_matches,
)
from autoware_carla_scenario.trajectory import RouteRoadsidePose

from . import _route_maps as rm

#: The route's centreline (y = -1.75) to the outer edge of the lane beside it.
KERB_M = 5.25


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


@pytest.fixture(scope="module")
def road() -> tuple[Any, Any]:
    lanelet_map = rm.crossroads()
    return lanelet_map, rm.routing_graph(lanelet_map)


def _frame(road: tuple[Any, Any]) -> RouteFrame:
    (match,) = find_route_matches(parse_route_search(_straight()), *road)
    return RouteFrame(match, *road)


class TestTheSearch:
    def test_it_reads_the_flag(self) -> None:
        assert parse_route_search(_straight(kerb_offset=True)).kerb_offset
        assert not parse_route_search(_straight()).kerb_offset
        with pytest.raises(ValueError, match="kerb_offset"):
            parse_route_search(_straight(kerb_offset="maybe"))

    def test_the_document_hands_it_to_the_search(self) -> None:
        route = RouteSearch.model_validate(_straight(kerb_offset=True))
        assert parse_route_search(route.to_sweep_dict()).kerb_offset
        plain = RouteSearch.model_validate(_straight()).to_sweep_dict()
        assert "kerb_offset" not in plain


class TestTheOffset:
    def test_it_is_where_a_roadside_pose_finds_the_kerb(
        self, road: tuple[Any, Any]
    ) -> None:
        frame = _frame(road)
        end = route_anchor_s(frame, "segment:0:end")
        assert kerb_offset_m(frame, 5.0, end) == pytest.approx(KERB_M)
        # A roadside pose at the kerb itself stands that far off the route.
        at = resolve_route_pose(
            RouteRoadsidePose(ds=20.0, side="kerb", kerb_distance=0.0, anchor="start"),
            frame,
        )
        assert isinstance(at, MapPose)
        assert abs(at.y - (-1.75)) == pytest.approx(KERB_M)

    def test_a_stretch_of_no_lane_has_none(self, road: tuple[Any, Any]) -> None:
        frame = _frame(road)
        entry = route_anchor_s(frame, "junction:0:entry")
        exit_ = route_anchor_s(frame, "junction:0:exit")
        inside = (entry + exit_) / 2.0
        assert kerb_offset_m(frame, inside, inside) is None


class TestEachCase:
    def test_a_placed_match_carries_it(self, road: tuple[Any, Any]) -> None:
        spec = parse_route_search(_straight(kerb_offset=True))
        (placed,) = find_placed_route_matches(spec, *road).placed
        assert placed.values[f"++{KERB_OFFSET_KEY}"] == pytest.approx(KERB_M)

    def test_without_the_flag_none_does(self, road: tuple[Any, Any]) -> None:
        spec = parse_route_search(_straight())
        (placed,) = find_placed_route_matches(spec, *road).placed
        assert not any(KERB_OFFSET_KEY in key for key in placed.values)

    def test_the_relations_read_it(self, road: tuple[Any, Any]) -> None:
        def cases(relation: str) -> list[list[str]]:
            return expand_sweep(
                {
                    "route": _straight(kerb_offset=True),
                    "constraints": {
                        "scenario.gap_m": [
                            {"type": "uniform", "low": 0.0, "high": 10.0}
                        ]
                    },
                    "relations": [relation],
                    "samples": 4,
                },
                road[0],
            )

        def gaps(found: list[list[str]]) -> list[float]:
            return [
                float(o.split("=", 1)[1])
                for case in found
                for o in case
                if o.startswith("scenario.gap_m=")
            ]

        # A made-up bound: the gap at least the kerb's distance less 2 m.
        kept = gaps(cases(f"scenario.gap_m >= {KERB_OFFSET_KEY} - 2.0"))
        assert len(kept) == 4
        assert min(kept) >= KERB_M - 2.0
        with pytest.raises(ValueError, match="hold for none"):
            cases(f"{KERB_OFFSET_KEY} > {KERB_M + 0.1}")

    def test_it_leaves_the_draws_of_the_other_parameters_as_they_were(
        self, road: tuple[Any, Any]
    ) -> None:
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

        assert drawn(kerb_offset=True) == drawn()


#: A document that draws a gap bounded by the kerb's distance (a made-up
#: bound).
DOCUMENT = """
id: kerb_offset_doc
title: A gap bounded by the kerb
parameters:
  - {name: gap_m, default: 20, unit: m, min: 0, max: 50}
sweep:
  constraints:
    gap_m: [{type: uniform, low: 0, high: 50}]
  relations:
    - "gap_m >= 2 * scenario.route.kerb_offset_m"
route:
  segments:
    - {kind: lane, length: {min: 60}}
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


class TestTheDocument:
    def _errors(self, **route: Any) -> list[str]:
        raw = yaml.safe_load(DOCUMENT)
        raw["route"].update(route)
        report = validate_document(ScenarioDocument.model_validate(raw))
        return [
            f"{i.path}: {i.message}" for i in report.issues if i.severity == "error"
        ]

    def test_a_relation_reads_it_where_the_route_measures_it(self) -> None:
        assert self._errors(kerb_offset=True) == []

    def test_without_the_flag_it_is_no_parameter(self) -> None:
        (error,) = self._errors()
        assert error.startswith("sweep.relations[0]:")
        assert KERB_OFFSET_KEY in error
