"""The route search holds the road users to their lanes (#4339).

A road user wider than a lane it drives along, or one that cannot pass the
ego side by side where its lane neighbours the ego's, makes the match one
that cannot place it: skipped by an expansion and by a run alike, as both
place with the same search (``find_placed_route_matches``), so ``match_index``
counts the same list (#4296).  The crossroads' lanes are 3.5 m wide, and
neighbours share their bound: their centrelines are 3.5 m apart.
"""

from __future__ import annotations

from typing import Any

import pytest

from autoware_carla_scenario.authoring.models import RouteSearch
from autoware_carla_scenario.authoring.parameters import resolve_route_dict
from autoware_carla_scenario.route.frame import RouteFrame, road_users_fit
from autoware_carla_scenario.route.model import (
    JunctionSegmentSpec,
    parse_route_search,
)
from autoware_carla_scenario.route.search import find_route_matches
from autoware_carla_scenario.sweeper.expand import find_placed_route_matches

from . import _route_maps as rm

LANE_W = 3.5


def _path_width(spec: Any) -> Any:
    junction = spec.segments[1]
    assert isinstance(junction, JunctionSegmentSpec)
    return junction.paths[0].width_m


def _straight(width_m: Any = None, **route: Any) -> dict[str, Any]:
    path: dict[str, Any] = {"approach": "opposite", "turn": "straight"}
    if width_m is not None:
        path["width_m"] = width_m
    return {
        "segments": [
            {"kind": "lane", "length": {"max": 60}},
            {
                "kind": "junction",
                "turn": "straight",
                "traffic_light": "yes",
                "paths": [path],
            },
            {"kind": "lane", "length": {"max": 50}},
        ],
        **route,
    }


@pytest.fixture(scope="module")
def road() -> tuple[Any, Any]:
    lanelet_map = rm.crossroads()
    return lanelet_map, rm.routing_graph(lanelet_map)


def _frame(road: tuple[Any, Any], raw: dict[str, Any]) -> tuple[RouteFrame, Any]:
    spec = parse_route_search(raw)
    (match,) = find_route_matches(spec, *road)
    return RouteFrame(match, *road), spec


def _fit(road: tuple[Any, Any], raw: dict[str, Any]) -> None:
    frame, spec = _frame(road, raw)
    road_users_fit(
        frame,
        spec.segments,
        0.0,
        frame.length,
        spec.ego_width_m,
        spec.road_user_width_m,
    )


class TestTheSearch:
    def test_it_reads_the_widths(self) -> None:
        spec = parse_route_search(_straight(2.5, road_user_width_m=2.3))
        assert spec.road_user_width_m == pytest.approx(2.3)
        assert _path_width(spec) == pytest.approx(2.5)

    @pytest.mark.parametrize("bad", [0, -1.0, float("nan"), True, "", "x"])
    def test_anything_but_a_width_is_refused(self, bad: Any) -> None:
        with pytest.raises(ValueError, match="road_user_width_m"):
            parse_route_search(_straight(road_user_width_m=bad))
        with pytest.raises(ValueError, match="width_m"):
            parse_route_search(_straight(bad))

    def test_the_document_hands_them_to_the_search(self) -> None:
        route = RouteSearch.model_validate(_straight(2.5, road_user_width_m=2.3))
        spec = parse_route_search(route.to_sweep_dict())
        assert spec.road_user_width_m == pytest.approx(2.3)
        assert _path_width(spec) == pytest.approx(2.5)
        plain = RouteSearch.model_validate(_straight()).to_sweep_dict()
        assert "road_user_width_m" not in plain
        assert "width_m" not in plain["segments"][1]["paths"][0]

    def test_they_may_be_expressions_over_the_parameters(self) -> None:
        raw = _straight("${2.5 if k == 1 else 0.8}", road_user_width_m="${w}")
        RouteSearch.model_validate(raw)
        resolved = resolve_route_dict(raw, {"k": 1, "w": 2.3})
        spec = parse_route_search(resolved)
        assert spec.road_user_width_m == pytest.approx(2.3)
        assert _path_width(spec) == pytest.approx(2.5)


class TestFitting:
    def test_no_width_checks_nothing(self, road: tuple[Any, Any]) -> None:
        _fit(road, _straight(ego_width_m=LANE_W + 1.0))

    def test_a_road_user_as_wide_as_the_lanes_fits(self, road: tuple[Any, Any]) -> None:
        _fit(road, _straight(LANE_W - 1e-6, road_user_width_m=LANE_W - 1e-6))

    def test_one_wider_than_the_ego_s_lanes_does_not(
        self, road: tuple[Any, Any]
    ) -> None:
        with pytest.raises(ValueError, match="road user on the ego's lanes"):
            _fit(road, _straight(road_user_width_m=LANE_W + 0.01))

    def test_one_wider_than_its_path_s_lanes_does_not(
        self, road: tuple[Any, Any]
    ) -> None:
        with pytest.raises(ValueError, match="from the opposite turning straight"):
            _fit(road, _straight(LANE_W + 0.01))

    def test_a_pair_abreast_nearer_than_half_their_widths_does_not(
        self, road: tuple[Any, Any]
    ) -> None:
        # Its lanes neighbour the ego's 3.5 m apart: 0.5 * (3.6 + 3.45) is
        # more, 0.5 * (3.5 + 3.45) is less.
        with pytest.raises(ValueError, match="runs abreast of the ego"):
            _fit(road, _straight(3.45, ego_width_m=3.6))
        _fit(road, _straight(3.45, ego_width_m=3.5))

    def test_a_path_that_only_crosses_is_never_abreast(
        self, road: tuple[Any, Any]
    ) -> None:
        raw = _straight(3.4, ego_width_m=3.6)
        raw["segments"][1]["paths"][0] = {
            "approach": "left",
            "turn": "straight",
            "width_m": 3.4,
        }
        _fit(road, raw)


class TestTheMatchesCounted:
    def test_a_width_every_lane_has_skips_nothing(self, road: tuple[Any, Any]) -> None:
        plain = find_placed_route_matches(parse_route_search(_straight()), *road)
        fits = find_placed_route_matches(
            parse_route_search(_straight(3.0, road_user_width_m=3.0)), *road
        )
        assert [p.match for p in fits.placed] == [p.match for p in plain.placed]
        assert fits.skipped == plain.skipped

    def test_a_width_no_lane_has_skips_every_match(self, road: tuple[Any, Any]) -> None:
        plain = find_placed_route_matches(parse_route_search(_straight()), *road)
        wide = find_placed_route_matches(
            parse_route_search(_straight(LANE_W + 0.01)), *road
        )
        assert plain.placed
        assert wide.placed == []
        assert wide.skipped == plain.skipped + len(plain.placed)


def test_a_case_s_document_has_its_widths_evaluated() -> None:
    """A run searches its case's route (the document resolved at the case's
    parameters): its widths' expressions are evaluated there, as an
    expansion evaluates them (#4339)."""
    from autoware_carla_scenario.authoring.models import ScenarioDocument
    from autoware_carla_scenario.authoring.parameters import resolve_document
    from autoware_carla_scenario.authoring.validator import validate_document

    document = ScenarioDocument.model_validate(
        {
            "version": 1,
            "id": "widths",
            "map": {"name": "Town01"},
            "parameters": [{"name": "k", "default": 0}],
            "entities": [{"id": "ego", "kind": "ego", "spawn": {"lanelet_id": 1}}],
            "route": _straight(
                "${2.5 if k == 1 else 0.8}", road_user_width_m="${2.3 if k else 1.0}"
            ),
        }
    )
    assert not [e for e in validate_document(document).errors if "width" in e.path]
    for k, along, ours in ((0, 0.8, 1.0), (1, 2.5, 2.3)):
        resolved = resolve_document(document, values={"k": k})
        assert resolved.route is not None
        spec = parse_route_search(resolved.route.to_sweep_dict())
        assert _path_width(spec) == pytest.approx(along)
        assert spec.road_user_width_m == pytest.approx(ours)
