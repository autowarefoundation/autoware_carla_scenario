"""The anchors a scenario reads on its route resolve on every case made.

A lane segment asking for a stop line, then a junction, is matched by the
route search; a case carries the match with its segment ends rounded
(:meth:`~autoware_carla_scenario.route.model.RouteMatch.to_config`), and the
run lays it on the map again.  ``junction:K:stop`` is read as the search
reads the stop line -- at the end of the route's lanelets before the
junction, summed from the map, with the ego's clearance -- not at the
rounded ``junction:K:entry``, which can lie just past a line at the junction
lanelet's start.

And a match on which an anchor the scenario reads does not resolve is
skipped by the placement an expansion and a run share
(:func:`~autoware_carla_scenario.sweeper.expand.find_placed_route_matches`),
as one the ego cannot be placed on is: no case is made that cannot run.

On the synthetic crossroads of :mod:`._route_maps`.
"""

from __future__ import annotations

from typing import Any, Optional

import pytest
import typesafe_carla.carla as carla
import yaml

from autoware_carla_scenario import EgoConfig, Lanelet2Pose, SpawnTransform
from autoware_carla_scenario.authoring.compiler import compile_document
from autoware_carla_scenario.authoring.hydra_config import build_scenario_config
from autoware_carla_scenario.authoring.models import ScenarioDocument
from autoware_carla_scenario.authoring.validator import validate_document
from autoware_carla_scenario.route.frame import RouteFrame
from autoware_carla_scenario.route.model import RouteMatch, parse_route_search
from autoware_carla_scenario.route.positions import route_anchor_s
from autoware_carla_scenario.route.search import find_route_matches
from autoware_carla_scenario.sweeper.expand import find_placed_route_matches

from . import _route_maps as rm

#: The decimals :meth:`RouteMatch.to_config` keeps of a route s: a case's
#: segment ends are off the match's by up to half the last one kept.
_KEPT_DECIMALS = 4
_ROUNDING = 0.5 * 10.0**-_KEPT_DECIMALS


def _road(**kwargs: Any) -> tuple[Any, Any]:
    lanelet_map = rm.crossroads(**kwargs)
    return lanelet_map, rm.routing_graph(lanelet_map)


def _search(**lane: Any) -> dict[str, Any]:
    return {
        "segments": [
            {"kind": "lane", "length": {"max": 60}, **lane},
            {"kind": "junction", "turn": "straight"},
            {"kind": "lane", "length": {"max": 50}},
        ]
    }


def _west_straight(road: tuple[Any, Any], search: dict[str, Any]) -> RouteMatch:
    (match,) = [
        m
        for m in find_route_matches(parse_route_search(search), *road)
        if rm.J[("W", "E")] in m.lanelet_ids
    ]
    return match


class TestTheStopLineGoingIn:
    def test_a_line_at_the_junction_s_start_is_found_past_a_rounded_end(
        self,
    ) -> None:
        """The W light's line at the junction's start (x = -10, route s 60),
        on the junction lanelets: a case whose route starts half a kept
        decimal later puts ``junction:0:entry`` that far past the line, and
        the stop is still the line's."""
        road = _road(junction_stop_x=-10.0)
        match = _west_straight(road, _search(traffic_light_stop_line="yes"))
        raw = match.to_config()
        raw["start_s"] = raw["start_s"] + _ROUNDING
        carried = RouteMatch.from_config(raw)
        assert carried is not None
        frame = RouteFrame(carried, *road)
        # The entry read off the match lies past the lanelets' end.
        lane_end = sum(frame.features.length(ll) for ll in frame.lanelets[:2])
        assert carried.start_s + carried.anchor_s("junction:0:entry") > lane_end
        assert route_anchor_s(frame, "junction:0:stop") == pytest.approx(
            60.0 - _ROUNDING, abs=1e-9
        )

    def test_a_twin_of_the_lanelet_holding_the_light_stops_at_its_line(
        self,
    ) -> None:
        """A route taking ``TWIN_LEFT``, the twin of the W left turn that no
        element names, stops at the line of the light the left turn holds,
        at the junction's start (route s 60)."""
        road = _road(junction_stop_x=-10.0, twin_left=True)
        search = {
            "segments": [
                {"kind": "lane", "length": {"max": 60}},
                {"kind": "junction", "turn": "left"},
                {"kind": "lane", "length": {"max": 50}},
            ]
        }
        (match,) = [
            m
            for m in find_route_matches(parse_route_search(search), *road)
            if rm.TWIN_LEFT in m.lanelet_ids
        ]
        frame = RouteFrame(match, *road)
        assert route_anchor_s(frame, "junction:0:stop") == pytest.approx(60.0, abs=1e-6)


class TestAMatchWhoseAnchorDoesNotResolve:
    def test_is_skipped_by_the_placement(self) -> None:
        """Only the W approach has a line going into the junction: with
        ``junction:0:stop`` read, every other approach's match is skipped,
        and counted as skipped."""
        road = _road()
        plain = find_placed_route_matches(parse_route_search(_search()), *road)
        reading = find_placed_route_matches(
            parse_route_search({**_search(), "anchors": ["junction:0:stop"]}), *road
        )
        assert plain.placed and not plain.skipped
        assert reading.placed and reading.skipped
        for placed in reading.placed:
            assert rm.W_IN2 in placed.match.lanelet_ids
            assert route_anchor_s(placed.frame, "junction:0:stop") == pytest.approx(
                58.0, abs=1e-6
            )
        assert len(reading.placed) < len(plain.placed)

    def test_a_search_asking_for_the_line_skips_none(self) -> None:
        road = _road()
        search = {
            **_search(traffic_light_stop_line="yes"),
            "anchors": ["junction:0:stop"],
        }
        found = find_placed_route_matches(parse_route_search(search), *road)
        assert found.placed and not found.skipped


class TestTheAnchorsOfASearch:
    def test_they_are_read(self) -> None:
        spec = parse_route_search(
            {**_search(), "anchors": ["junction:0:stop", " junction:0:stop "]}
        )
        assert spec.anchors == ("junction:0:stop",)

    @pytest.mark.parametrize("anchors", ["junction:0:stop", ["nowhere"], [3]])
    def test_a_bad_one_is_refused(self, anchors: Any) -> None:
        with pytest.raises(ValueError):
            parse_route_search({**_search(), "anchors": anchors})


_DOCUMENT = """
version: 1
id: anchors_read
map: {name: Town01}
entities:
  - {id: ego, kind: ego}
  - {id: car, kind: vehicle}
route:
  segments:
    - {kind: lane, length: {min: 40, max: 200}, stop_line: 'yes'}
    - {kind: junction, turn: straight}
    - {kind: lane, length: {max: 50}}
actions:
  - id: car_placed
    type: spawn
    actor: car
    trigger:
      type: route_progress
      params: {value: 0.0, anchor: start}
    params:
      route_pose: lane anchor=junction:0:centre ds=10
assertions:
  pass:
    - type: route_progress
      params: {anchor: 'junction:0:stop', rule: greater_than_or_equal, value: 0.0}
    - type: route_progress
      params: {anchor: end, rule: greater_than_or_equal, value: -2.0}
  fail:
    - type: timeout
      params: {timeout_seconds: 60}
"""


class TestTheDocument:
    def test_it_hands_the_map_anchors_it_reads_to_the_search(self) -> None:
        document = ScenarioDocument.model_validate(yaml.safe_load(_DOCUMENT))
        assert document.route_anchors() == ["junction:0:centre", "junction:0:stop"]
        raw = document.route_search_dict()
        assert raw is not None
        assert parse_route_search(raw).anchors == (
            "junction:0:centre",
            "junction:0:stop",
        )

    def test_the_expansion_s_search_has_them(self) -> None:
        document = ScenarioDocument.model_validate(yaml.safe_load(_DOCUMENT))
        config = build_scenario_config(document)
        assert config["sweep"]["route"]["anchors"] == [
            "junction:0:centre",
            "junction:0:stop",
        ]

    def test_a_card_left_out_is_not_read(self) -> None:
        raw = yaml.safe_load(_DOCUMENT)
        raw["actions"][0]["enabled"] = False
        document = ScenarioDocument.model_validate(raw)
        assert document.route_anchors() == ["junction:0:stop"]

    def test_none_read_writes_none(self) -> None:
        raw = yaml.safe_load(_DOCUMENT)
        raw["actions"] = []
        raw["assertions"]["pass"] = raw["assertions"]["pass"][1:]
        document = ScenarioDocument.model_validate(raw)
        assert document.route is not None
        assert document.route_search_dict() == document.route.to_sweep_dict()


#: A routing card reading two map anchors in its trees alone: its trigger's
#: and its waypoint condition's (#4488).
_TREES_DOCUMENT = """
version: 1
id: anchors_of_a_card_s_trees
map: {name: Town01}
entities:
  - {id: ego, kind: ego}
  - {id: car, kind: vehicle, spawn: {hidden: true}}
route:
  segments:
    - {kind: lane, length: {min: 40, max: 200}, stop_line: 'yes'}
    - {kind: junction, turn: straight}
    - {kind: lane, length: {max: 50}}
actions:
  - id: car_drives
    type: routing
    actor: car
    trigger:
      type: route_progress
      params: {value: 0.0, anchor: 'junction:0:centre'}
    params:
      path_source: route
      mode: follow
      time_domain: none
      speed_ms: 8.0
      route_vertices:
        - {kind: lane, ds: 0}
        - {kind: lane, ds: 10}
    advance_conditions:
      - vertex: 2
        condition:
          type: route_progress
          params: {value: -5, anchor: 'junction:0:stop'}
assertions:
  pass:
    - type: route_progress
      params: {anchor: end, rule: greater_than_or_equal, value: -2.0}
  fail:
    - type: timeout
      params: {timeout_seconds: 60}
"""


class TestTheTreesOfACardLeftOut:
    """A card :func:`compile_document` leaves out -- an action with
    ``enabled: false``, or any action of an entity so -- contributes no
    anchor from its trigger or its waypoint conditions either (#4488)."""

    @staticmethod
    def _document(left_out: Optional[str]) -> ScenarioDocument:
        raw = yaml.safe_load(_TREES_DOCUMENT)
        if left_out == "action":
            raw["actions"][0]["enabled"] = False
        if left_out == "entity":
            raw["entities"][1]["enabled"] = False
        document = ScenarioDocument.model_validate(raw)
        assert validate_document(document).ok
        return document

    def test_an_enabled_card_s_trees_are_read(self) -> None:
        document = self._document(None)
        assert document.route_anchors() == ["junction:0:centre", "junction:0:stop"]
        config = build_scenario_config(document)
        assert config["sweep"]["route"]["anchors"] == [
            "junction:0:centre",
            "junction:0:stop",
        ]

    @pytest.mark.parametrize("left_out", ["action", "entity"])
    def test_a_card_left_out_reads_none(self, left_out: str) -> None:
        document = self._document(left_out)
        assert compile_document(document).disabled_actions == ("car_drives",)
        assert document.route_anchors() == []
        config = build_scenario_config(document)
        assert "anchors" not in config["sweep"]["route"]

    def test_an_action_of_a_disabled_entity_reads_no_params(self) -> None:
        raw = yaml.safe_load(_DOCUMENT)
        raw["entities"][1]["enabled"] = False
        document = ScenarioDocument.model_validate(raw)
        assert document.route_anchors() == ["junction:0:stop"]

    def test_an_assertion_about_a_disabled_entity_is_read(self) -> None:
        """An assertion is always compiled, so its anchor is read though the
        entity it is about is left out."""
        raw = yaml.safe_load(_TREES_DOCUMENT)
        raw["entities"][1]["enabled"] = False
        raw["assertions"]["fail"].append(
            {
                "type": "distance",
                "params": {
                    "entity": "car",
                    "route_pose": "lane anchor=junction:0:centre ds=10",
                    "rule": "less_than",
                    "value": 2.0,
                },
            }
        )
        document = ScenarioDocument.model_validate(raw)
        report = validate_document(document)
        assert not [i for i in report.errors if "assertions" in i.path], [
            (i.path, i.message) for i in report.errors
        ]
        assert compile_document(document).disabled_entities == ("car",)
        assert document.route_anchors() == ["junction:0:centre"]
        config = build_scenario_config(document)
        assert config["sweep"]["route"]["anchors"] == ["junction:0:centre"]


class _Searched(Exception):
    """Raised by the stand-in search with the spec a run searched with."""


def _run_anchors(
    document: ScenarioDocument,
    params: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> list[str]:
    """The anchors a run that is not expanded searches the map with, at
    *params*: its search is stopped before it runs."""
    from autoware_carla_scenario.coordinate.map_manager import (  # noqa: PLC0415
        MapManager,
    )
    from autoware_carla_scenario.declarative import (  # noqa: PLC0415
        DeclarativeScenario,
        DeclarativeScenarioConfig,
    )
    from autoware_carla_scenario.route import clear_scenario_route  # noqa: PLC0415
    from autoware_carla_scenario.sweeper import expand  # noqa: PLC0415

    def searched(spec: Any, *args: Any, **kwargs: Any) -> Any:
        raise _Searched(list(spec.anchors))

    monkeypatch.setattr(expand, "find_placed_route_matches", searched)
    saved = MapManager._instance
    MapManager.reset()
    manager = MapManager.get_instance()
    manager._lanelet_map, manager._routing_graph = _road()
    manager._mgrs_offset = (0.0, 0.0)
    manager._z_offset = 0.0
    try:
        scenario = DeclarativeScenario(
            EgoConfig(
                spawn_location=SpawnTransform(
                    carla.Transform(carla.Location(x=0.0, y=0.0, z=0.0))
                )
            ),
            spawn_pose=Lanelet2Pose(lanelet_id=0, s=0.0),
            config=DeclarativeScenarioConfig(params=params),
            document=document,
        )
        with pytest.raises(_Searched) as searched_with:
            scenario._prepare_route()
    finally:
        clear_scenario_route()
        MapManager._instance = saved
    return list(searched_with.value.args[0])


class TestARunReadsTheExpansionsAnchors:
    """A run that is not expanded searches with the anchors of the document
    as written, the expansion's ``sweep.route.anchors``, whatever its case's
    ``enabled`` expressions resolve to: the matches skipped agree (#4488)."""

    @staticmethod
    def _document(where: str, enabled: Any) -> ScenarioDocument:
        raw = yaml.safe_load(_TREES_DOCUMENT)
        raw["parameters"] = [{"name": "on", "default": 0, "min": 0, "max": 1}]
        if where == "action":
            raw["actions"][0]["enabled"] = enabled
        else:
            raw["entities"][1]["enabled"] = enabled
        document = ScenarioDocument.model_validate(raw)
        assert validate_document(document).ok
        return document

    @pytest.mark.parametrize("where", ["action", "entity"])
    @pytest.mark.parametrize("on", [0, 1])
    def test_an_enabled_expression_counts_in_every_case(
        self, where: str, on: int, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        document = self._document(where, "${on}")
        exported = build_scenario_config(document)["sweep"]["route"]["anchors"]
        assert exported == ["junction:0:centre", "junction:0:stop"]
        assert _run_anchors(document, {"on": on}, monkeypatch) == exported

    @pytest.mark.parametrize("where", ["action", "entity"])
    def test_a_literal_false_is_dropped_by_both(
        self, where: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        document = self._document(where, False)
        assert "anchors" not in build_scenario_config(document)["sweep"]["route"]
        assert _run_anchors(document, {"on": 1}, monkeypatch) == []


class TestARowWithAnExpression:
    """A route row with an expression in another field (``ds: ${gap}``)
    parses only once a case resolves it; its ``anchor`` is read as stated,
    by the expansion and by a run alike (#4488)."""

    @staticmethod
    def _document(vertices: Any = None, pose: Optional[str] = None) -> ScenarioDocument:
        raw = yaml.safe_load(_TREES_DOCUMENT)
        raw["parameters"] = [
            {"name": "gap", "default": 10, "min": 0, "max": 20},
            {"name": "d", "default": 10, "min": 0, "max": 20},
            {"name": "k", "default": 0, "min": 0, "max": 0},
        ]
        action = raw["actions"][0]
        del action["trigger"]
        del action["advance_conditions"]
        if vertices is not None:
            action["params"]["route_vertices"] = vertices
        if pose is not None:
            raw["assertions"]["fail"].append(
                {
                    "type": "distance",
                    "params": {
                        "entity": "car",
                        "route_pose": pose,
                        "rule": "less_than",
                        "value": 2.0,
                    },
                }
            )
        document = ScenarioDocument.model_validate(raw)
        report = validate_document(document)
        assert report.ok, [(i.path, i.message) for i in report.errors]
        return document

    def _both(
        self, document: ScenarioDocument, monkeypatch: pytest.MonkeyPatch
    ) -> tuple[list[str], list[str]]:
        exported = build_scenario_config(document)["sweep"]["route"].get("anchors", [])
        return exported, _run_anchors(document, {}, monkeypatch)

    @pytest.mark.parametrize(
        "vertices",
        [
            [
                {"kind": "lane", "ds": 0},
                {"kind": "lane", "anchor": "junction:0:stop", "ds": "${gap}"},
            ],
            "lane ds=0\nlane anchor=junction:0:stop ds=${gap}",
        ],
        ids=["rows", "text"],
    )
    def test_a_waypoint_s_anchor_is_read(
        self, vertices: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        exported, run = self._both(self._document(vertices=vertices), monkeypatch)
        assert exported == run == ["junction:0:stop"]

    def test_a_route_pose_s_anchor_is_read(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        document = self._document(pose="lane anchor=junction:0:centre ds=${d}")
        exported, run = self._both(document, monkeypatch)
        assert exported == run == ["junction:0:centre"]

    def test_an_anchor_that_is_an_expression_is_left_out_by_both(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``anchor: junction:${k}:stop`` is no anchor as written: neither
        the expansion nor a run reads it, so the two lists stay one."""
        document = self._document(
            vertices=[
                {"kind": "lane", "ds": 0},
                {"kind": "lane", "anchor": "junction:${k}:stop", "ds": 5},
            ]
        )
        exported, run = self._both(document, monkeypatch)
        assert exported == run == []
