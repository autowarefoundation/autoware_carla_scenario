"""A logical scenario as a document: the route search, route vertices, progress.

What a transpiler writes -- the route search, ``route_vertices`` on a *Follow
Trajectory* card, ``route_progress`` triggers and waypoint conditions,
``spawn`` cards -- is read, validated, round-tripped, compiled and built
into the framework's own runtime objects here; the editor shows and edits the
route search; and :class:`DeclarativeScenario` picks a route on the loaded map.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import typesafe_carla.carla as carla
import yaml

from autoware_carla_scenario import (
    EgoConfig,
    RoutingAction,
    RoutingMode,
    Lanelet2Pose,
    RouteCrossingPose,
    RouteCrosswalkPose,
    RouteLanePose,
    RouteArrivalTimeCondition,
    RouteProgressCondition,
    SpawnTransform,
    TurnAction,
)
from autoware_carla_scenario.actions.spawn import SpawnAction
from autoware_carla_scenario.authoring.builders import (
    instantiate_action,
    instantiate_condition,
)
from autoware_carla_scenario.authoring.compiler import BuildContext, compile_document
from autoware_carla_scenario.authoring.hydra_config import (
    MAP_EXCLUSION_REF,
    ROUTE_EXCLUDED_KEYS,
    build_scenario_config,
)
from autoware_carla_scenario.authoring.models import (
    JunctionSegment,
    LaneSegment,
    ScenarioDocument,
)
from autoware_carla_scenario.authoring.persistence import dump_yaml
from autoware_carla_scenario.authoring.starter import new_document
from autoware_carla_scenario.authoring.validator import validate_document
from autoware_carla_scenario.coordinate.map_manager import MapManager
from autoware_carla_scenario.declarative import (
    DeclarativeScenario,
    DeclarativeScenarioConfig,
)
from autoware_carla_scenario.route import (
    RouteMatch,
    clear_scenario_route,
    parse_route_search,
    scenario_route,
)
from autoware_carla_scenario.route.model import (
    JunctionSegmentSpec,
    LaneSegmentSpec,
    RouteSegmentMatch,
)
from autoware_carla_scenario.route.search import find_route_matches
from autoware_carla_scenario.sweeper.expand import (
    expand_route,
    find_placed_route_matches,
    placed_route_matches,
)

from . import _route_maps as rm
from ._exported_config import registered_document, resolved_config

#: The document a transpiler writes for "the ego turns left at a signalised
#: junction; an oncoming car comes through it; a pedestrian waits at the
#: crosswalk on the way out" -- every new feature once.
LOGICAL = """
id: logical_left_turn
title: Left turn with an oncoming car
timeout_seconds: 60
route:
  segments:
    - kind: lane
      length: {min: 30, max: 60}
      lanes_left: {max: 0}
      opposite_lane: yes
      shape: straight
    - kind: junction
      turn: left
      traffic_light: yes
      crossing_from_opposite: yes
      crosswalk_exit: any
    - kind: lane
      length: {max: 40}
  ego_spawn_s: 5.0
  ego_goal: true
  ego_goal_margin: 2.0
  match_index: 0
  max_matches: 16
entities:
  - {id: ego, kind: ego, driven_by: autopilot}
  - id: oncoming
    kind: vehicle
    spawn: {hidden: true}
  - id: walker
    kind: pedestrian
    spawn: {hidden: true}
actions:
  - id: oncoming_drive
    type: routing
    actor: oncoming
    trigger:
      type: route_progress
      params: {value: -40, anchor: "junction:0:entry"}
    params:
      path_source: route
      mode: follow
      time_domain: none
      speed_ms: 8.0
      route_vertices:
        - {kind: crossing, junction: 0, approach: opposite, turn: straight, distance: -30}
        - {kind: crossing, junction: 0, approach: opposite, turn: straight, distance: 0}
        - {kind: crossing, junction: 0, approach: opposite, turn: straight, distance: 25}
    advance_conditions:
      - vertex: 2
        condition:
          type: route_progress
          params: {value: -5, anchor: "junction:0:entry"}
  - id: walker_cross
    type: routing
    actor: walker
    trigger:
      type: route_progress
      params: {value: 0, anchor: "junction:0:entry"}
    params:
      path_source: route
      mode: follow
      time_domain: none
      speed_ms: 1.3
      route_vertices: |
        crosswalk junction=0 leg=exit side=right along=-1.5
        crosswalk junction=0 leg=exit side=right along=6
  - id: parked
    type: routing
    actor: ego
    phase: post_tick
    trigger:
      type: route_progress
      params: {value: 1000}
    params:
      path_source: route
      time_domain: none
      route_vertices:
        - {kind: lane, ds: 0}
        - {kind: opposite, ds: 10, lane: 1, anchor: "segment:0:start"}
        - {kind: roadside, ds: 20, side: left, kerb_distance: 1.0, anchor: start}
  - id: oncoming_enters
    type: spawn
    actor: oncoming
    trigger:
      type: route_progress
      params: {value: -40, anchor: "junction:0:entry"}
    params:
      speed_ms: 8.0
      route_pose: "crossing junction=0 approach=opposite turn=straight distance=-30"
  - id: walker_enters
    type: spawn
    actor: walker
    trigger:
      type: route_progress
      params: {value: 0, anchor: "junction:0:entry"}
    params:
      speed_ms: 1.3
      route_pose: "crosswalk junction=0 leg=exit side=right along=-1.5"
assertions:
  pass:
    - type: route_progress
      params: {value: -1.0, anchor: end}
  fail:
    - type: timeout
      params: {timeout_seconds: 60}
"""


def _approx_pose(
    lanelet_id: int, s: float, t: float = 0.0, heading: float = 0.0
) -> Any:
    """A Lanelet2 pose compared with its s approximately."""
    return Lanelet2Pose(lanelet_id, pytest.approx(s), t, heading)  # type: ignore[arg-type]


def _document(text: str = LOGICAL) -> ScenarioDocument:
    return ScenarioDocument.model_validate(yaml.safe_load(text))


def _raw(text: str = LOGICAL) -> dict[str, Any]:
    return copy.deepcopy(yaml.safe_load(text))


def _messages(document: ScenarioDocument, severity: str = "error") -> list[str]:
    return [
        i.message for i in validate_document(document).issues if i.severity == severity
    ]


# ---------------------------------------------------------------------------
# The document
# ---------------------------------------------------------------------------


class TestTheDocument:
    def test_it_is_valid(self) -> None:
        report = validate_document(_document())
        assert report.ok, report.errors

    def test_it_round_trips(self) -> None:
        document = _document()
        again = ScenarioDocument.model_validate(
            yaml.safe_load(dump_yaml(document.to_yaml_dict()))
        )
        assert again.to_yaml_dict() == document.to_yaml_dict()
        assert again.route is not None
        lane, junction, _out = again.route.segments
        assert isinstance(lane, LaneSegment) and lane.opposite_lane == "yes"
        assert isinstance(junction, JunctionSegment)

    def test_a_junctions_form_and_ways_in_reach_the_search(self) -> None:
        raw = _raw()
        raw["route"]["segments"][1].update(
            form="t_junction", approach_from_opposite=False
        )
        document = ScenarioDocument.model_validate(raw)
        assert document.route is not None
        junction = parse_route_search(document.route.to_sweep_dict()).segments[1]
        assert isinstance(junction, JunctionSegmentSpec)
        assert (junction.form, junction.approach_from_opposite) == (
            "t_junction",
            "no",
        )
        summary = document.route.segments[1].summary()
        assert "form t_junction" in summary
        assert "way in from opposite: no" in summary
        raw["route"]["segments"][1]["form"] = "roundabout"
        with pytest.raises(ValueError, match="roundabout"):
            ScenarioDocument.model_validate(raw)

    def test_a_junctions_paths_reach_the_search(self) -> None:
        raw = _raw()
        raw["route"]["segments"][1]["paths"] = [
            {"approach": "same", "turn": "right"},
            {"approach": "left", "turn": "straight", "before": {"min": 30.0}},
        ]
        document = ScenarioDocument.model_validate(raw)
        assert document.route is not None
        dumped = document.route.to_sweep_dict()
        assert dumped["segments"][1]["paths"] == [
            {"approach": "same", "turn": "right"},
            {"approach": "left", "turn": "straight", "before": {"min": 30.0}},
        ]
        junction = parse_route_search(dumped).segments[1]
        assert isinstance(junction, JunctionSegmentSpec)
        assert [(p.approach, p.turn) for p in junction.paths] == [
            ("same", "right"),
            ("left", "straight"),
        ]
        assert junction.paths[1].before.min == 30.0
        summary = document.route.segments[1].summary()
        assert "path from same turning right" in summary
        assert "path from left turning straight (before >= 30 m)" in summary
        # A path's private area is shown as its other keys are (#3542).
        raw["route"]["segments"][1]["paths"][0]["private"] = "yes"
        private = ScenarioDocument.model_validate(raw).route
        assert private is not None
        assert "path from same turning right (private area: yes)" in (
            private.segments[1].summary()
        )
        # A junction's length reaches the search, and says nothing unset.
        raw["route"]["segments"][1]["length"] = {"min": 15.0, "max": 25.0}
        bounded = ScenarioDocument.model_validate(raw)
        assert bounded.route is not None
        spec = parse_route_search(bounded.route.to_sweep_dict()).segments[1]
        assert isinstance(spec, JunctionSegmentSpec)
        assert (spec.length.min, spec.length.max) == (15.0, 25.0)
        assert "length" not in _document().route.to_sweep_dict()["segments"][1]  # type: ignore[union-attr]
        # A junction asking for none says nothing of them.
        assert "paths" not in _document().route.to_sweep_dict()["segments"][1]  # type: ignore[union-attr]

    def test_a_route_timeout_reaches_the_search(self) -> None:
        raw = _raw()
        raw["route"]["timeout"] = {"lane_speed_mps": 5.0, "junction_speed_mps": 1.5}
        document = ScenarioDocument.model_validate(raw)
        assert document.route is not None
        dumped = document.route.to_sweep_dict()
        assert dumped["timeout"] == {
            "lane_speed_mps": 5.0,
            "junction_speed_mps": 1.5,
            "margin_s": 0.0,
        }
        timeout = parse_route_search(dumped).timeout
        assert timeout is not None and timeout.junction_speed_mps == 1.5
        assert "timeout" not in _document().route.to_sweep_dict()  # type: ignore[union-attr]
        raw["route"]["timeout"] = {"lane_speed_mps": 0.0, "junction_speed_mps": 1.5}
        with pytest.raises(ValueError, match="lane_speed_mps"):
            ScenarioDocument.model_validate(raw)

    def test_a_document_without_a_route_says_nothing_of_one(self) -> None:
        assert "route" not in ScenarioDocument().to_yaml_dict()

    def test_a_typo_in_a_segment_is_refused(self) -> None:
        raw = _raw()
        raw["route"]["segments"][1]["lenght"] = {"max": 3}
        with pytest.raises(ValueError, match="lenght"):
            ScenarioDocument.model_validate(raw)

    def test_the_route_search_reads_back_as_the_search(self) -> None:
        document = _document()
        assert document.route is not None
        spec = parse_route_search(document.route.to_sweep_dict())
        assert spec.junction_count == 1
        lane = spec.segments[0]
        assert isinstance(lane, LaneSegmentSpec) and lane.lanes_left.max == 0
        assert (spec.ego_spawn_s, spec.ego_goal_margin, spec.max_matches) == (
            5.0,
            2.0,
            16,
        )


class TestValidation:
    def test_route_vertices_and_progress_need_a_route(self) -> None:
        raw = _raw()
        del raw["route"]
        messages = _messages(ScenarioDocument.model_validate(raw))
        assert any("Route vertices are placed" in m for m in messages)
        assert any("Route progress is measured" in m for m in messages)

    @pytest.mark.parametrize("routed", [True, False])
    def test_an_entity_distance_along_the_route_needs_a_route(
        self, routed: bool
    ) -> None:
        """#4662: without a route search it raised on its first check; it is
        refused at its measure wherever a condition goes: a trigger, a
        waypoint condition, an assertion and inside a composition."""

        def along_route() -> dict[str, Any]:
            return {
                "type": "entity_distance",
                "params": {
                    "source": "ego",
                    "target": "walker",
                    "measure": "route",
                    "distance_type": "LONGITUDINAL",
                    "rule": "less_than",
                    "distance": 10.0,
                },
            }

        raw = _raw()
        if not routed:
            del raw["route"]
        raw["actions"][0]["trigger"] = along_route()
        raw["actions"][0]["advance_conditions"][0]["condition"] = along_route()
        raw["assertions"]["pass"].append(along_route())
        raw["assertions"]["fail"].append({"type": "all", "children": [along_route()]})
        document = ScenarioDocument.model_validate(raw)
        found = {
            i.path
            for i in validate_document(document).errors
            if i.message.startswith("An entity distance along the route")
        }
        expected = {
            "actions[0].trigger.measure",
            "actions[0].advance_conditions[0].condition.measure",
            "assertions.pass[1].measure",
            "assertions.fail[1].children[0].measure",
        }
        assert found == (set() if routed else expected)

    @pytest.mark.parametrize("routed", [True, False])
    def test_a_selectors_where_on_the_route_needs_a_route(self, routed: bool) -> None:
        """#4664: a selector's where is checked every tick, as a trigger is,
        so its route measures -- an entity distance along the route, a route
        progress, a route pose -- need the route search there too."""
        where = {
            "type": "all",
            "children": [
                {
                    "type": "entity_distance",
                    "params": {
                        "source": "ego",
                        "target": "$candidate",
                        "measure": "route",
                        "distance_type": "LONGITUDINAL",
                        "rule": "less_than",
                        "distance": 10.0,
                    },
                },
                {
                    "type": "route_progress",
                    "params": {"value": -5, "anchor": "junction:0:entry"},
                },
                {
                    "type": "distance",
                    "params": {
                        "entity": "$candidate",
                        "route_pose": [
                            {"kind": "lane", "anchor": "junction:0:entry", "ds": -5}
                        ],
                        "rule": "less_than",
                        "distance": 30.0,
                    },
                },
            ],
        }
        raw = _raw()
        if not routed:
            del raw["route"]
        raw["selectors"] = [
            {
                "id": "near_ego",
                "kinds": ["pedestrian"],
                "pick": {"type": "first"},
                "where": where,
            }
        ]
        document = ScenarioDocument.model_validate(raw)
        found = {
            (i.path, i.object_id)
            for i in validate_document(document).errors
            if i.path.startswith("selectors[0].where")
        }
        assert document.selectors[0].where is not None
        children = document.selectors[0].where.children
        expected = {
            ("selectors[0].where.children[0].measure", children[0].id),
            ("selectors[0].where.children[1]", children[1].id),
            ("selectors[0].where.children[2].route_pose", children[2].id),
        }
        assert found == (set() if routed else expected)

    @staticmethod
    def _gap_to_the_candidate(route_pose: Any) -> dict[str, Any]:
        raw = _raw()
        raw["selectors"] = [
            {
                "id": "near_ego",
                "kinds": ["pedestrian"],
                "pick": {"type": "first"},
                "where": {
                    "type": "distance",
                    "params": {
                        "entity": "ego",
                        "rule": "less_than",
                        "distance": 30,
                        "route_pose": route_pose,
                    },
                },
            }
        ]
        return raw

    def test_a_where_s_route_pose_may_take_the_candidate_as_its_ref(self) -> None:
        """#4664 review: the compiler replaces ``$candidate`` in a mapping
        row's ``ref``, so it is no unknown entity there."""
        raw = self._gap_to_the_candidate(
            [
                {
                    "kind": "lane",
                    "anchor": "junction:0:entry",
                    "ds": -5,
                    "gap": 1.0,
                    "ref": "$candidate",
                }
            ]
        )
        document = ScenarioDocument.model_validate(raw)
        assert [
            i for i in validate_document(document).errors if "ref" in i.message
        ] == []
        compiled = compile_document(document)
        (selector,) = compiled.selectors
        (candidate,) = selector.candidates
        assert candidate.entity_id == "walker" and candidate.where is not None
        (row,) = candidate.where.params["route_pose"]
        assert row["ref"] == candidate.role

    def test_a_where_s_text_route_pose_may_not(self) -> None:
        """A text row is not rewritten for each candidate: refused, saying
        to write it as a mapping, rather than failing to compile."""
        raw = self._gap_to_the_candidate(
            "lane anchor=junction:0:entry ds=-5 gap=1.0 ref=$candidate"
        )
        issues = [
            i
            for i in validate_document(ScenarioDocument.model_validate(raw)).errors
            if i.path == "selectors[0].where.route_pose"
        ]
        assert len(issues) == 1
        assert "write this one as a mapping" in issues[0].message

    def test_the_candidate_is_no_ref_outside_a_where(self) -> None:
        raw = _raw()
        raw["actions"][0]["trigger"] = {
            "type": "distance",
            "params": {
                "entity": "ego",
                "rule": "less_than",
                "distance": 30,
                "route_pose": [
                    {
                        "kind": "lane",
                        "anchor": "junction:0:entry",
                        "ds": -5,
                        "gap": 1.0,
                        "ref": "$candidate",
                    }
                ],
            },
        }
        messages = _messages(ScenarioDocument.model_validate(raw))
        assert any("only in a selector's where" in m for m in messages)

    def test_a_selectors_where_anchor_the_pattern_lacks(self) -> None:
        raw = _raw()
        raw["selectors"] = [
            {
                "id": "near_ego",
                "kinds": ["pedestrian"],
                "pick": {"type": "first"},
                "where": {
                    "type": "route_progress",
                    "params": {"value": -5, "anchor": "junction:4:entry"},
                },
            }
        ]
        paths = {
            i.path
            for i in validate_document(ScenarioDocument.model_validate(raw)).errors
        }
        assert "selectors[0].where.anchor" in paths

    def test_a_selectors_where_off_the_route_needs_none(self) -> None:
        """A where that measures nothing on the route is not refused without
        one."""
        raw = _raw()
        del raw["route"]
        raw["selectors"] = [
            {
                "id": "near_ego",
                "kinds": ["pedestrian"],
                "pick": {"type": "first"},
                "where": {
                    "type": "entity_distance",
                    "params": {
                        "source": "ego",
                        "target": "$candidate",
                        "measure": "lane",
                        "rule": "less_than",
                        "distance": 10.0,
                    },
                },
            }
        ]
        errors = [
            i
            for i in validate_document(ScenarioDocument.model_validate(raw)).errors
            if i.path.startswith("selectors")
        ]
        assert errors == []

    def test_a_selectors_where_anchor_is_searched(self) -> None:
        """#4664: an anchor a where reads is one the route search resolves,
        as a trigger's is."""
        raw = _raw()
        raw["selectors"] = [
            {
                "id": "near_ego",
                "kinds": ["pedestrian"],
                "pick": {"type": "first"},
                "where": {
                    "type": "route_progress",
                    "params": {"value": -5, "anchor": "junction:0:stop"},
                },
            }
        ]
        document = ScenarioDocument.model_validate(raw)
        assert "junction:0:stop" in document.route_anchors()
        assert "junction:0:stop" not in _document().route_anchors()

    def test_an_entity_distance_off_the_route_needs_none(self) -> None:
        raw = _raw()
        del raw["route"]
        raw["assertions"]["pass"] = [
            {
                "type": "entity_distance",
                "params": {"source": "ego", "target": "walker", "measure": measure},
            }
            for measure in ("entity", "lane")
        ]
        messages = _messages(ScenarioDocument.model_validate(raw))
        assert not [m for m in messages if "entity distance along the route" in m]

    def test_an_anchor_or_junction_the_pattern_lacks(self) -> None:
        raw = _raw()
        raw["actions"][0]["trigger"]["params"]["anchor"] = "junction:1:entry"
        raw["actions"][0]["params"]["route_vertices"][0]["junction"] = 2
        messages = _messages(ScenarioDocument.model_validate(raw))
        assert any("has 1 junction(s)" in m for m in messages)
        assert any("Route vertex 1: junction 2" in m for m in messages)

    @pytest.mark.parametrize(
        ("segment", "fine"), [(0, True), (2, True), (1, False), (3, False)]
    )
    def test_a_lane_segment_s_crosswalk_names_a_lane_segment(
        self, segment: int, fine: bool
    ) -> None:
        """``crosswalk segment=K`` stands on lane segment K's crosswalk: its
        junction is not read, the segment must be a lane one."""
        raw = _raw()
        raw["actions"][0]["params"]["route_vertices"] = (
            f"crosswalk segment={segment} side=kerb along=-0.5\n"
            f"crosswalk segment={segment} side=opposite along=-0.5\n"
        )
        raw["route"]["segments"][segment if fine else 0]["crosswalk"] = "yes"
        messages = _messages(ScenarioDocument.model_validate(raw))
        if fine:
            assert messages == []
        else:
            assert any(f"Route vertex 1: segment {segment}" in m for m in messages)

    @pytest.mark.parametrize(("segment", "fine"), [(0, True), (2, True), (1, False)])
    def test_a_segment_s_crosswalk_anchor_names_a_lane_segment(
        self, segment: int, fine: bool
    ) -> None:
        """``segment:K:crosswalk`` is refused on a junction segment, as the
        ``crosswalk segment=K`` vertex is (#4292): a route progress, a route
        arrival time, an ego stop and a route vertex's ``anchor``."""
        anchor = f"segment:{segment}:crosswalk"
        raw = _raw()
        raw["route"]["segments"][segment if fine else 0]["crosswalk"] = "yes"
        raw["actions"][0]["trigger"]["params"]["anchor"] = anchor
        raw["assertions"]["pass"][0] = {
            "type": "route_arrival_time",
            "params": {"seconds": 4.0, "anchor": anchor},
        }
        raw["route"]["ego_stops"] = [{"anchor": anchor, "ds": -5}]
        raw["actions"][2]["params"]["route_vertices"][1]["anchor"] = anchor
        issues = {
            i.path: i.message
            for i in validate_document(ScenarioDocument.model_validate(raw)).issues
            if i.severity == "error"
        }
        if fine:
            assert issues == {}
            return
        why = f"anchor {anchor!r}: the route search's segment 1 is no lane segment."
        assert issues == {
            "actions[0].trigger.anchor": f"Route progress: {why}",
            "assertions.pass[0].anchor": f"Route arrival time: {why}",
            "route.ego_stops[0].anchor": f"Ego stop: {why}",
            "actions[2].route_vertices": f"Route vertex 2: {why}",
        }, issues

    def test_a_crossing_found_on_the_map_wants_crosses_yes(self) -> None:
        # Where the oncoming path crosses the route: a crossing pose from
        # origin=cross and a cross: anchor are refused at run time on a match
        # whose path does not cross, so the search should ask for one.
        raw = _raw()
        raw["actions"][0]["params"]["route_vertices"][1]["origin"] = "cross"
        raw["actions"][0]["trigger"]["params"]["anchor"] = "cross:0:opposite:straight"
        warnings = _messages(ScenarioDocument.model_validate(raw), "warning")
        unasked = [m for m in warnings if "does not ask for one" in m]
        assert any(m.startswith("Route vertex 2:") for m in unasked), warnings
        assert any(m.startswith("Route progress:") for m in unasked), warnings
        assert 'crosses: "yes"' in unasked[0]
        # Asked for: no warning.  A paths entry of another turn does not count.
        raw["route"]["segments"][1]["paths"] = [
            {"approach": "opposite", "turn": "left", "crosses": "yes"}
        ]
        warnings = _messages(ScenarioDocument.model_validate(raw), "warning")
        assert [m for m in warnings if "does not ask for one" in m]
        raw["route"]["segments"][1]["paths"] = [
            {"approach": "opposite", "turn": "straight", "crosses": "yes"}
        ]
        warnings = _messages(ScenarioDocument.model_validate(raw), "warning")
        assert not [m for m in warnings if "does not ask for one" in m]

    def test_a_crossing_named_the_other_way_round_is_not_warned_of(self) -> None:
        # The anchor names the approach by direction, the paths entry by the
        # traffic (or the other way round): the same path on some maps, so
        # whether the search asks for it is not known here.
        raw = _raw()
        raw["actions"][0]["trigger"]["params"]["anchor"] = "cross:0:left:straight"
        raw["route"]["segments"][1]["paths"] = [
            {"approach": "kerb", "turn": "straight", "crosses": "yes"}
        ]
        warnings = _messages(ScenarioDocument.model_validate(raw), "warning")
        assert not [m for m in warnings if "does not ask for one" in m], warnings
        raw["actions"][0]["trigger"]["params"]["anchor"] = "cross:0:offside:straight"
        raw["route"]["segments"][1]["paths"] = [
            {"approach": "right", "turn": "straight", "crosses": "yes"}
        ]
        warnings = _messages(ScenarioDocument.model_validate(raw), "warning")
        assert not [m for m in warnings if "does not ask for one" in m], warnings
        # Never the same path: still warned of.
        raw["route"]["segments"][1]["paths"] = [
            {"approach": "opposite", "turn": "straight", "crosses": "yes"}
        ]
        warnings = _messages(ScenarioDocument.model_validate(raw), "warning")
        assert [m for m in warnings if "does not ask for one" in m], warnings

    def test_a_crossing_of_any_turn_is_hinted_a_paths_entry_with_a_turn(
        self,
    ) -> None:
        # A paths entry needs its turn: the hint for a cross: anchor of any
        # turn must not suggest an entry without one.
        raw = _raw()
        raw["actions"][0]["trigger"]["params"]["anchor"] = "cross:0:opposite"
        warnings = _messages(ScenarioDocument.model_validate(raw), "warning")
        unasked = [m for m in warnings if "does not ask for one" in m]
        assert unasked, warnings
        assert "turn: <left|right|straight>" in unasked[0]
        assert "name the same turn" in unasked[0]

    def test_a_cross_anchor_counting_a_path_of_any_turn_is_refused(self) -> None:
        raw = _raw()
        raw["actions"][0]["trigger"]["params"]["anchor"] = "cross:0:opposite:any:1"
        errors = _messages(ScenarioDocument.model_validate(raw))
        assert any(
            m.startswith("Route progress:") and "counted within a turn" in m
            for m in errors
        ), errors

    def test_an_ego_stop_anchor_the_pattern_lacks(self) -> None:
        # #3543: checked against the pattern as a route_progress anchor is,
        # not left to fail when the case runs.
        raw = _raw()
        raw["route"]["ego_stops"] = [
            {"ds": 5},
            {"anchor": "junction:0:entry", "ds": -10},
            {"anchor": "junction:5:entry", "ds": -10},
            {"anchor": "segment:9:end"},
        ]
        document = ScenarioDocument.model_validate(raw)
        issues = {
            i.path: i
            for i in validate_document(document).issues
            if i.message.startswith("Ego stop")
        }
        assert set(issues) == {
            "route.ego_stops[2].anchor",
            "route.ego_stops[3].anchor",
        }, issues
        junction = issues["route.ego_stops[2].anchor"]
        assert junction.severity == "error"
        assert junction.message == (
            "Ego stop: anchor 'junction:5:entry': the route has 1 junction(s)."
        )
        segment = issues["route.ego_stops[3].anchor"]
        assert segment.severity == "error"
        assert "the route has 3 segment(s)" in segment.message

    def test_an_ego_stop_at_a_crossing_wants_crosses_yes(self) -> None:
        raw = _raw()
        raw["route"]["ego_stops"] = [{"anchor": "cross:0:opposite:straight"}]
        warnings = [
            i
            for i in validate_document(ScenarioDocument.model_validate(raw)).issues
            if i.severity == "warning" and "does not ask for one" in i.message
        ]
        assert any(
            i.path == "route.ego_stops[0].anchor" and i.message.startswith("Ego stop:")
            for i in warnings
        ), warnings
        raw["route"]["segments"][1]["paths"] = [
            {"approach": "opposite", "turn": "straight", "crosses": "yes"}
        ]
        assert not [
            m
            for m in _messages(ScenarioDocument.model_validate(raw), "warning")
            if m.startswith("Ego stop")
        ]

    def test_a_distance_condition_measures_to_a_route_pose(self) -> None:
        from autoware_carla_scenario.authoring.builders import instantiate_condition
        from autoware_carla_scenario.conditions import EntityPositionDistanceCondition
        from autoware_carla_scenario.trajectory.model import RouteLanePose

        raw = _raw()
        raw["actions"][0]["trigger"] = {
            "type": "distance",
            "params": {
                "entity": "ego",
                "route_pose": [
                    {"kind": "lane", "anchor": "junction:0:entry", "ds": -5.0}
                ],
                "rule": "less_than",
                "distance": 30.0,
            },
        }
        document = ScenarioDocument.model_validate(raw)
        assert not _messages(document)
        trigger = compile_document(document).actions[0].trigger
        assert trigger is not None
        built = instantiate_condition(trigger, BuildContext(scenario=None))
        assert isinstance(built, EntityPositionDistanceCondition)
        assert isinstance(built._at.position, RouteLanePose)
        raw["actions"][0]["trigger"]["params"]["route_pose"][0]["anchor"] = (
            "junction:4:entry"
        )
        messages = _messages(ScenarioDocument.model_validate(raw))
        assert any("junction" in m for m in messages)

    def test_condition_route_issues_name_the_field_not_the_id(self) -> None:
        # #3156: a route check on a condition is reported at its dotted
        # document path, as the same checks on an action are, its node id
        # going in object_id.
        raw = _raw()
        raw["actions"][0]["advance_conditions"][0]["condition"]["params"]["anchor"] = (
            "junction:4:entry"
        )
        raw["assertions"]["pass"][0]["params"] = {"value": 5.0, "anchor": "end"}
        raw["assertions"]["fail"].append(
            {
                "type": "any",
                "children": [
                    {
                        "type": "distance",
                        "params": {
                            "entity": "ego",
                            "route_pose": [
                                {"kind": "lane", "anchor": "junction:4:entry"}
                            ],
                            "rule": "less_than",
                            "distance": 30.0,
                        },
                    }
                ],
            }
        )
        document = ScenarioDocument.model_validate(raw)
        issues = {
            i.path: i
            for i in validate_document(document).issues
            if i.message.startswith(("Route progress", "Route vertex"))
        }
        gate = document.actions[0].advance_conditions[0].condition
        anchor = issues["actions[0].advance_conditions[0].condition.anchor"]
        assert anchor.severity == "error" and anchor.object_id == gate.id
        bound = issues["assertions.pass[0].value"]
        assert bound.severity == "warning"
        assert bound.object_id == document.assertions.pass_conditions[0].id
        pose = issues["assertions.fail[1].children[0].route_pose"]
        child = document.assertions.fail_conditions[1].children[0]
        assert pose.object_id == child.id
        assert not [i for i in issues.values() if i.path == i.object_id]

    def test_condition_route_issues_without_a_route_name_the_node(self) -> None:
        raw = _raw()
        del raw["route"]
        document = ScenarioDocument.model_validate(raw)
        found = {
            (i.path, i.object_id)
            for i in validate_document(document).issues
            if i.message.startswith("Route progress is measured")
        }
        trigger = document.actions[0].trigger
        assert trigger is not None
        assert ("actions[0].trigger", trigger.id) in found
        assert (
            "actions[0].advance_conditions[0].condition",
            document.actions[0].advance_conditions[0].condition.id,
        ) in found
        assert (
            "assertions.pass[0]",
            document.assertions.pass_conditions[0].id,
        ) in found

    def test_a_traffic_signal_on_a_route_junction(self) -> None:
        from autoware_carla_scenario.actions import (
            TrafficLightTarget,
            TrafficSignalAction,
        )

        raw = _raw()
        raw["actions"].append(
            {
                "id": "light",
                "type": "traffic_signal",
                "params": {
                    "state": "Red",
                    "target": "route",
                    "route_junction": 0,
                    "route_approach": "same",
                    "route_turn": "left",
                },
            }
        )
        document = ScenarioDocument.model_validate(raw)
        assert not _messages(document)
        built = instantiate_action(
            compile_document(document).actions[-1], BuildContext(scenario=None)
        )
        assert isinstance(built, TrafficSignalAction)
        assert built._route and not built._all_lights
        assert (built._route_junction, built._route_approach, built._route_turn) == (
            0,
            "same",
            "left",
        )
        raw["actions"][-1]["params"]["route_junction"] = 2
        messages = _messages(ScenarioDocument.model_validate(raw))
        assert any("Route junction 2" in m for m in messages)
        assert TrafficLightTarget.ROUTE.value == "route"

    @pytest.mark.parametrize("junction", ["abc", "1.5"])
    def test_a_route_junction_that_is_no_number_is_reported_not_raised(
        self, junction: str
    ) -> None:
        """validate_document runs on every editor render: raising here made
        every request for the draft a 500 (#2166)."""
        raw = _raw()
        raw["actions"].append(
            {
                "id": "light",
                "type": "traffic_signal",
                "params": {
                    "state": "Red",
                    "target": "route",
                    "route_junction": junction,
                },
            }
        )
        report = validate_document(ScenarioDocument.model_validate(raw))
        junction_errors = [
            i
            for i in report.errors
            if i.path.endswith("route_junction") and i.object_id == "light"
        ]
        assert [i.message for i in junction_errors] == [
            "Route junction must be a whole number."
        ]

    def test_a_spawn_cards_route_pose_is_checked_as_route_vertices_are(self) -> None:
        raw = _raw()
        raw["actions"][4]["params"]["route_pose"] = "crosswalk junction=3 leg=exit"
        messages = _messages(ScenarioDocument.model_validate(raw))
        assert any("Route vertex 1: junction 3" in m for m in messages)
        raw["actions"][4]["params"]["route_pose"] = "lane ds=1\nlane ds=2"
        built = compile_document(ScenarioDocument.model_validate(raw))
        with pytest.raises(ValueError, match="one route vertex"):
            instantiate_action(built.actions[4], BuildContext(scenario=None))

    def test_a_malformed_vertex_is_reported_against_its_field(self) -> None:
        raw = _raw()
        raw["actions"][1]["params"]["route_vertices"] = "crosswalk leg=sideways\nlane"
        messages = _messages(ScenarioDocument.model_validate(raw))
        assert any("Route vertices: vertex 1" in m and "leg" in m for m in messages)

    def test_a_route_search_the_search_refuses(self) -> None:
        raw = _raw()
        raw["route"]["segments"][0]["length"] = {"min": 90, "max": 60}
        messages = _messages(ScenarioDocument.model_validate(raw))
        assert any("above its max" in m for m in messages)
        raw["route"]["segments"] = []
        messages = _messages(ScenarioDocument.model_validate(raw))
        assert any("at least one segment" in m for m in messages)
        # #2551: a lane min the search, growing it to 300 m with no max,
        # could never meet.
        raw = _raw()
        raw["route"]["segments"][0]["length"] = {"min": 400}
        messages = _messages(ScenarioDocument.model_validate(raw))
        assert any("set length.max too" in m for m in messages)

    def test_a_route_and_a_constraint_search_together(self) -> None:
        raw = _raw()
        raw["entities"][1]["spawn"] = {
            "mode": "constraint_search",
            "lanelet_id": 5,
            "constraints": [{"type": "is_junction"}],
        }
        messages = _messages(ScenarioDocument.model_validate(raw))
        assert any("route search already decides" in m for m in messages)

    def test_two_goals(self) -> None:
        raw = _raw()
        raw["entities"][0]["goal"] = {"lanelet_id": 4}
        messages = _messages(ScenarioDocument.model_validate(raw))
        assert any("route.ego_goal to false" in m for m in messages)
        raw["route"]["ego_goal"] = False
        assert _messages(ScenarioDocument.model_validate(raw)) == []

    def test_an_autoware_ego_is_given_the_routes_goal(self) -> None:
        raw = _raw()
        raw["entities"][0]["driven_by"] = "autoware"
        assert _messages(ScenarioDocument.model_validate(raw)) == []
        raw["route"]["ego_goal"] = False
        messages = _messages(ScenarioDocument.model_validate(raw))
        assert any("Autoware ego has no goal" in m for m in messages)

    def test_a_visible_npc_on_a_fixed_lanelet_is_one_maps(self) -> None:
        raw = _raw()
        raw["entities"][1]["spawn"] = {"lanelet_id": 5}
        warnings = _messages(ScenarioDocument.model_validate(raw), "warning")
        assert any("names a lanelet of one map" in m for m in warnings)
        assert any("not spawned out of the world" in m for m in warnings)

    def test_a_hidden_entity_brought_in_by_a_spawn_card_is_not_stranded(self) -> None:
        warnings = _messages(_document(), "warning")
        assert not any("stays there for the run" in m for m in warnings)

    def test_a_spawn_card_with_no_place_on_a_parked_entity_is_rejected(self) -> None:
        # It has no spawn of its own to come up at (#2014).
        raw = _raw()
        card = next(a for a in raw["actions"] if a["id"] == "oncoming_enters")
        del card["params"]["route_pose"]
        errors = _messages(ScenarioDocument.model_validate(raw))
        assert any(
            "where it was declared" in m and "no lanelet of its own" in m
            for m in errors
        )
        # Said once: the entity itself is not refused for it (#2281).
        assert not any("positive lanelet ID" in m for m in errors)

    def test_one_on_a_lanelet_of_one_map_is_warned_about(self) -> None:
        raw = _raw()
        card = next(a for a in raw["actions"] if a["id"] == "oncoming_enters")
        del card["params"]["route_pose"]
        raw["entities"][1]["spawn"] = {"hidden": True, "lanelet_id": 5}
        document = ScenarioDocument.model_validate(raw)
        assert not any("where it was declared" in m for m in _messages(document))
        warnings = _messages(document, "warning")
        assert any("where it was declared" in m and "one map" in m for m in warnings)


# ---------------------------------------------------------------------------
# Compiled and built
# ---------------------------------------------------------------------------


class TestBuild:
    def test_the_cards_build_framework_objects(self) -> None:
        compiled = compile_document(_document())
        ctx = BuildContext(scenario=None)
        oncoming = instantiate_action(compiled.actions[0], ctx)
        assert isinstance(oncoming, RoutingAction)
        assert oncoming.mode is RoutingMode.FOLLOW
        vertices = oncoming.trajectory.vertices
        assert vertices[0].position == RouteCrossingPose(
            junction=0, approach="opposite", distance=-30.0, turn="straight"
        )
        assert isinstance(vertices[1].advance, RouteProgressCondition)
        assert oncoming.trajectory.is_relative
        trigger = oncoming._condition
        assert isinstance(trigger, RouteProgressCondition)
        assert trigger.get_details()["anchor"] == "junction:0:entry"
        assert trigger.get_details()["entity_name"] == "Ego"

        parked = instantiate_action(compiled.actions[2], ctx)
        assert isinstance(parked, RoutingAction)
        assert parked.trajectory.vertices[0].position == RouteLanePose()

        from autoware_carla_scenario.actions import SpawnAction

        enters = instantiate_action(compiled.actions[3], ctx)
        assert isinstance(enters, SpawnAction)
        assert enters.entity_name == oncoming._entity_name
        # A Spawn card with a route pose is placed on the route.
        walks_in = instantiate_action(compiled.actions[4], ctx)
        assert isinstance(walks_in, SpawnAction)
        assert walks_in._at is not None
        assert walks_in._at.position == RouteCrosswalkPose(
            junction=0, leg="exit", side="right", along=-1.5
        )

    def test_the_assertion_builds(self) -> None:
        compiled = compile_document(_document())
        condition = instantiate_condition(
            compiled.pass_conditions[0], BuildContext(scenario=None)
        )
        assert isinstance(condition, RouteProgressCondition)
        assert condition.get_details()["value"] == -1.0

    def test_a_route_arrival_time_builds(self) -> None:
        raw = _raw()
        raw["assertions"]["pass"][0] = {
            "type": "route_arrival_time",
            "params": {
                "seconds": 4.0,
                "anchor": "junction:0:entry",
                "value": -2.4,
            },
        }
        document = ScenarioDocument.model_validate(raw)
        assert validate_document(document).ok
        condition = instantiate_condition(
            compile_document(document).pass_conditions[0], BuildContext(scenario=None)
        )
        assert isinstance(condition, RouteArrivalTimeCondition)
        details = condition.get_details()
        assert (details["seconds"], details["anchor"], details["value"]) == (
            4.0,
            "junction:0:entry",
            -2.4,
        )
        assert details["rule"] == "LESS_THAN_OR_EQUAL"
        assert details["entity_name"] == "Ego"

    def test_a_route_arrival_time_against_a_partner_builds(self) -> None:
        raw = _raw()
        raw["assertions"]["pass"][0] = {
            "type": "route_arrival_time",
            "params": {"seconds": 1.5, "partner": "PARTNER", "partner_speed_ms": 1.4},
        }
        raw["assertions"]["pass"][0]["params"]["partner"] = "walker"
        condition = instantiate_condition(
            compile_document(ScenarioDocument.model_validate(raw)).pass_conditions[0],
            BuildContext(scenario=None),
        )
        details = condition.get_details()
        assert details["partner_speed_ms"] == 1.4
        assert details["partner"] == "npc2"  # its role name
        assert details["anchor"] == "start"  # none given: the partner's place

    def test_a_route_arrival_time_speeding_up_builds(self) -> None:
        raw = _raw()
        raw["parameters"] = [{"name": "a", "default": 1.0, "min": 0.5, "max": 2.0}]
        raw["assertions"]["pass"][0] = {
            "type": "route_arrival_time",
            "params": {
                "seconds": 1.5,
                "partner": "walker",
                "partner_speed_ms": 1.4,
                "acceleration_mps2": "${a}",
                "max_speed_ms": 11.111,
            },
        }
        document = ScenarioDocument.model_validate(raw)
        assert validate_document(document).ok
        condition = instantiate_condition(
            compile_document(document).pass_conditions[0], BuildContext(scenario=None)
        )
        details = condition.get_details()
        assert (details["acceleration_mps2"], details["max_speed_ms"]) == (
            1.0,
            11.111,
        )

    def test_a_route_arrival_time_without_them_builds_as_before(self) -> None:
        raw = _raw()
        raw["assertions"]["pass"][0] = {
            "type": "route_arrival_time",
            "params": {"seconds": 4.0, "anchor": "junction:0:entry"},
        }
        condition = instantiate_condition(
            compile_document(ScenarioDocument.model_validate(raw)).pass_conditions[0],
            BuildContext(scenario=None),
        )
        details = condition.get_details()
        assert details["acceleration_mps2"] is None
        assert details["max_speed_ms"] is None

    def test_a_route_arrival_time_needs_a_route_and_an_anchor_it_has(self) -> None:
        raw = _raw()
        raw["assertions"]["pass"][0] = {
            "type": "route_arrival_time",
            "params": {"seconds": 4.0, "anchor": "junction:3:entry"},
        }
        messages = _messages(ScenarioDocument.model_validate(raw))
        assert any(m.startswith("Route arrival time: ") for m in messages)
        del raw["route"]
        messages = _messages(ScenarioDocument.model_validate(raw))
        assert any("Route arrival time is measured" in m for m in messages)

    @staticmethod
    def _arrival_issues(params: dict[str, Any], **extra: Any) -> list[tuple[str, str]]:
        """The errors of the document with a route arrival time of *params*
        as its pass condition, as (path, message)."""
        raw = _raw()
        raw["assertions"]["pass"][0] = {"type": "route_arrival_time", "params": params}
        raw.update(extra)
        return [
            (i.path, i.message)
            for i in validate_document(ScenarioDocument.model_validate(raw)).issues
            if i.severity == "error"
        ]

    @pytest.mark.parametrize(
        ("params", "path"),
        [
            pytest.param(
                {"partner": "walker", "seconds": 1.5},
                "assertions.pass[0].partner_speed_ms",
                id="no-speed",
            ),
            pytest.param(
                {"partner": "walker", "seconds": 1.5, "partner_speed_ms": None},
                "assertions.pass[0].partner_speed_ms",
                id="null-speed",
            ),
            pytest.param(
                {"partner": "walker", "partner_speed_ms": 0},
                "assertions.pass[0].partner_speed_ms",
                id="speed-0",
            ),
            pytest.param(
                {"partner": "walker", "partner_speed_ms": -1.4},
                "assertions.pass[0].partner_speed_ms",
                id="negative-speed",
            ),
            pytest.param(
                {"partner_speed_ms": 1.4},
                "assertions.pass[0].partner_speed_ms",
                id="speed-without-partner",
            ),
            pytest.param(
                {"partner": "walker", "partner_speed_ms": 1.4, "anchor": "start"},
                "assertions.pass[0].anchor",
                id="partner-and-anchor",
            ),
        ],
    )
    def test_a_partner_combination_the_condition_refuses_is_an_error(
        self, params: dict[str, Any], path: str
    ) -> None:
        """Each one passed validation and compiled, then raised in the
        constructor at scenario setup (#4217)."""
        issues = self._arrival_issues(params)
        assert path in [p for p, _ in issues], issues
        # The constructor refuses it too: the check says no more than it.
        with pytest.raises(ValueError):
            RouteArrivalTimeCondition(**params, label="arrival")

    @pytest.mark.parametrize(
        ("params", "path"),
        [
            pytest.param(
                {"acceleration_mps2": 1.0},
                "assertions.pass[0].max_speed_ms",
                id="acceleration-alone",
            ),
            pytest.param(
                {"max_speed_ms": 11.1, "acceleration_mps2": None},
                "assertions.pass[0].acceleration_mps2",
                id="top-speed-alone",
            ),
            pytest.param(
                {"acceleration_mps2": 0, "max_speed_ms": 11.1},
                "assertions.pass[0].acceleration_mps2",
                id="acceleration-0",
            ),
            pytest.param(
                {"acceleration_mps2": 1.0, "max_speed_ms": -1},
                "assertions.pass[0].max_speed_ms",
                id="negative-top-speed",
            ),
        ],
    )
    def test_a_speeding_up_the_condition_refuses_is_an_error(
        self, params: dict[str, Any], path: str
    ) -> None:
        issues = self._arrival_issues({"seconds": 1.5, **params})
        assert path in [p for p, _ in issues], issues
        with pytest.raises(ValueError):
            RouteArrivalTimeCondition(seconds=1.5, **params, label="arrival")

    @pytest.mark.parametrize(
        "params",
        [
            pytest.param({"partner": "walker", "partner_speed_ms": 1.4}, id="partner"),
            pytest.param(
                {
                    "partner": "walker",
                    "partner_speed_ms": 1.4,
                    "acceleration_mps2": 1.0,
                    "max_speed_ms": 11.111,
                },
                id="partner-speeding-up",
            ),
            pytest.param(
                {"acceleration_mps2": None, "max_speed_ms": None},
                id="no-speeding-up",
            ),
            pytest.param(
                {"partner": "walker", "partner_speed_ms": 1.4, "anchor": ""},
                id="partner-blank-anchor",
            ),
            pytest.param(
                {"partner": "", "partner_speed_ms": None, "anchor": "end"},
                id="blank-partner",
            ),
            pytest.param({"anchor": "junction:0:entry", "value": -2.0}, id="anchor"),
            pytest.param({}, id="neither"),
        ],
    )
    def test_the_forms_the_condition_takes_are_no_error(
        self, params: dict[str, Any]
    ) -> None:
        assert self._arrival_issues({"seconds": 1.5, **params}) == []
        RouteArrivalTimeCondition(seconds=1.5, **params, label="arrival")

    def test_a_parameterised_partner_speed_is_judged_case_by_case(self) -> None:
        parameters = [{"name": "v", "default": 1.4, "min": 0.0, "max": 3.0}]
        params = {"partner": "walker", "partner_speed_ms": "${v}"}
        assert self._arrival_issues(params, parameters=parameters) == []
        swept = self._arrival_issues(
            params,
            parameters=parameters,
            sweep={"constraints": {"v": [{"type": "values", "values": [1.4, 0.0]}]}},
        )
        assert any(
            path == "assertions.pass[0].partner_speed_ms" for path, _ in swept
        ), swept

    def test_the_hydra_config(self) -> None:
        config = build_scenario_config(_document())
        assert config["sweep"] == {
            "route": _document().route.to_sweep_dict(),  # type: ignore[union-attr]
            # The map's exclusion list, as a constraint would name it (#2454).
            "exclude": {key: MAP_EXCLUSION_REF for key in ROUTE_EXCLUDED_KEYS},
        }
        assert config["scenario"]["route"]["lanelet_ids"] == []
        assert "constraints" not in config["sweep"]
        # The keys the expansion writes are declared, so struct mode takes them.
        written = RouteMatch((1,), 0.0, 1.0, ()).to_config()
        # case_count and drawn_params are the expansion's own, written beside
        # the match (a gate's case coverage, docs/gate.md).
        assert set(config["scenario"]["route"]) == {
            *written,
            "case_count",
            "drawn_params",
        }
        # The document's: none, so the route's end (an expansion's, or the
        # scenario's own search) is the goal.
        assert resolved_config(_document(), config)["ego"]["goal_lanelet_id"] is None

    def test_the_package_config_class_takes_the_route_keys(self) -> None:
        config = build_scenario_config(_document())
        scenario = {k: v for k, v in config["scenario"].items() if k != "name"}
        DeclarativeScenarioConfig(name="x", **scenario)


# ---------------------------------------------------------------------------
# The run picks its route
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def road() -> tuple[Any, Any]:
    lanelet_map = rm.crossroads()
    return lanelet_map, rm.routing_graph(lanelet_map)


@pytest.fixture
def loaded(road: tuple[Any, Any]) -> Iterator[None]:
    saved = MapManager._instance
    MapManager.reset()
    manager = MapManager.get_instance()
    manager._lanelet_map, manager._routing_graph = road
    manager._mgrs_offset = (0.0, 0.0)
    manager._z_offset = 0.0
    yield
    clear_scenario_route()
    MapManager._instance = saved


def _scenario(
    document: ScenarioDocument, route: dict[str, Any] | None = None
) -> DeclarativeScenario:
    return DeclarativeScenario(
        EgoConfig(
            spawn_location=SpawnTransform(
                carla.Transform(carla.Location(x=0.0, y=0.0, z=0.0))
            )
        ),
        spawn_pose=Lanelet2Pose(lanelet_id=0, s=0.0),
        config=DeclarativeScenarioConfig(route=route or {}),
        document=document,
    )


#: A route of one lane, 30 m or more: on the crossroads, ten matches, the
#: lanelets of none of them shared with another's.
LANE_ONLY = """
id: lane_only
title: Any lane
timeout_seconds: 60
route:
  segments:
    - kind: lane
      length: {min: 30}
  ego_spawn_s: 5.0
  ego_goal: true
  ego_goal_margin: 2.0
  match_index: 0
  max_matches: 50
entities:
  - {id: ego, kind: ego, driven_by: autopilot}
assertions:
  pass:
    - type: route_progress
      params: {value: -1.0, anchor: end}
  fail:
    - type: timeout
      params: {timeout_seconds: 60}
"""


def _lane_only(**route: Any) -> ScenarioDocument:
    raw = _raw(LANE_ONLY)
    raw["route"].update(route)
    return ScenarioDocument.model_validate(raw)


def _unexpanded(
    document: ScenarioDocument, route_exclude: Any = None
) -> DeclarativeScenario:
    """*document*'s scenario, run without a match, off *route_exclude*."""
    return DeclarativeScenario(
        EgoConfig(
            spawn_location=SpawnTransform(
                carla.Transform(carla.Location(x=0.0, y=0.0, z=0.0))
            )
        ),
        spawn_pose=Lanelet2Pose(lanelet_id=0, s=0.0),
        config=DeclarativeScenarioConfig(route_exclude=route_exclude),
        document=document,
    )


def _expanded_routes(
    document: ScenarioDocument, road: tuple[Any, Any], excluded: list[int]
) -> list[dict[str, str]]:
    """The cases ``scenario-expand`` makes of *document*'s route search on
    *road*, under the ``sweep.exclude`` its export writes, each
    ``{key: value}``."""
    assert document.route is not None
    cases = expand_route(
        document.route.to_sweep_dict(),
        road[0],
        exclude={key: excluded for key in ROUTE_EXCLUDED_KEYS},
    )
    return [dict(override.split("=", 1) for override in case) for case in cases]


class TestTheUnexpandedRunExcludesWhatTheExpansionDoes:
    """#3835: a run that was not expanded searches its route off the lanelets
    ``scenario.route_exclude`` names, and counts ``match_index`` over the
    matches the expansion makes its cases of."""

    def test_it_skips_a_match_through_an_excluded_lanelet(self, loaded: None) -> None:
        # Unexcluded, match 0 is the first lanelet pair.
        scenario = _unexpanded(_lane_only())
        scenario._prepare_route()
        match = scenario_route()
        assert match is not None and match.lanelet_ids == (101, 102)
        # 102 is the route's second lanelet and its goal's: excluded, the
        # run takes the next match, and counts the matches left.
        scenario = _unexpanded(_lane_only(), [102, 301])
        scenario._prepare_route()
        match = scenario_route()
        assert match is not None and match.lanelet_ids == (111, 112)
        assert scenario._spawn_pose == _approx_pose(111, 5.0)
        assert scenario._case_count == 8
        # It counts matches, not the grid's combinations on them (#3986).
        assert scenario._matches_counted

    @pytest.mark.parametrize("spawn_s", [5.0, 85.0])
    @pytest.mark.parametrize("excluded", [[], [102, 301], [212, 401, 502]])
    def test_match_index_takes_the_expansions_case(
        self,
        loaded: None,
        road: tuple[Any, Any],
        spawn_s: float,
        excluded: list[int],
    ) -> None:
        """Case N of the expansion is match_index N of a run, the matches
        the ego cannot be placed on (85 m along a route of 80 m) skipped by
        both."""
        cases = _expanded_routes(_lane_only(ego_spawn_s=spawn_s), road, excluded)
        assert cases
        for index, case in enumerate(cases):
            scenario = _unexpanded(
                _lane_only(ego_spawn_s=spawn_s, match_index=index), excluded
            )
            scenario._prepare_route()
            match = scenario_route()
            assert match is not None
            lanelets = str(list(match.lanelet_ids)).replace(" ", "")
            assert lanelets == case["scenario.route.lanelet_ids"]
            spawn = scenario._spawn_pose
            assert spawn is not None
            assert str(spawn.lanelet_id) == case["ego.spawn_lanelet_id"]
            assert scenario.goal_pose is not None
            assert str(scenario.goal_pose.lanelet_id) == case["ego.goal_lanelet_id"]
            assert str(scenario._case_count) == case["scenario.route.case_count"]
            assert not set(match.lanelet_ids) & set(excluded)
        # One past the last case is past the run's matches too.
        with pytest.raises(ValueError, match=f"has {len(cases)} matching route"):
            _unexpanded(
                _lane_only(ego_spawn_s=spawn_s, match_index=len(cases)), excluded
            )._prepare_route()

    def test_it_logs_its_skips_quietly_naming_its_list(
        self, loaded: None, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Each skip at debug level, naming scenario.route_exclude, and a
        summary once: no warning with a traceback per match on every run."""
        import logging

        caplog.set_level(logging.DEBUG)
        _unexpanded(_lane_only(ego_spawn_s=85.0), [102])._prepare_route()
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
        skips = [
            r.getMessage() for r in caplog.records if "skipping it" in r.getMessage()
        ]
        assert any("which scenario.route_exclude names" in m for m in skips)
        assert any("cannot place the ego" in m for m in skips)
        assert all(
            r.levelno == logging.DEBUG and r.exc_info is None
            for r in caplog.records
            if "skipping it" in r.getMessage()
        )
        assert any("route match(es) skipped" in r.getMessage() for r in caplog.records)

    def test_the_expansion_names_sweep_exclude(
        self, road: tuple[Any, Any], caplog: pytest.LogCaptureFixture
    ) -> None:
        import logging

        caplog.set_level(logging.INFO)
        _expanded_routes(_lane_only(), road, [102])
        assert any(
            "which sweep.exclude names" in r.getMessage() for r in caplog.records
        )

    def test_every_match_excluded_is_refused(
        self, loaded: None, road: tuple[Any, Any]
    ) -> None:
        document = _lane_only()
        assert document.route is not None
        matches = find_route_matches(
            parse_route_search(document.route.to_sweep_dict()), *road
        )
        everything = sorted({lid for m in matches for lid in m.lanelet_ids})
        with pytest.raises(ValueError, match="every one of the 10 route"):
            _unexpanded(document, everything)._prepare_route()

    @pytest.mark.parametrize("value", ["3", 3, [True], [2.5], ["x"], [None], {"a": 1}])
    def test_a_route_exclude_that_is_no_list_of_ids_is_refused(
        self, loaded: None, value: Any
    ) -> None:
        with pytest.raises(ValueError, match=r"scenario\.route_exclude"):
            _unexpanded(_lane_only(), value)._prepare_route()

    def test_null_excludes_nothing(self, loaded: None) -> None:
        scenario = _unexpanded(_lane_only(), None)
        scenario._prepare_route()
        assert scenario._case_count == 10

    def test_an_expanded_case_does_not_read_it(
        self, loaded: None, road: tuple[Any, Any]
    ) -> None:
        """Its match is the expansion's, already off the excluded lanelets."""
        document = _lane_only()
        assert document.route is not None
        match = find_route_matches(
            parse_route_search(document.route.to_sweep_dict()), *road
        )[0]
        scenario = DeclarativeScenario(
            EgoConfig(
                spawn_location=SpawnTransform(
                    carla.Transform(carla.Location(x=0.0, y=0.0, z=0.0))
                )
            ),
            spawn_pose=Lanelet2Pose(lanelet_id=101, s=5.0),
            config=DeclarativeScenarioConfig(
                route=match.to_config(), route_exclude=[101]
            ),
            document=document,
        )
        scenario._prepare_route()
        taken = scenario_route()
        assert taken is not None and taken.lanelet_ids == (101, 102)
        # Its count is the expansion's: combinations times matches.
        assert not scenario._matches_counted

    def test_the_export_writes_the_maps_list_for_it(self) -> None:
        config = build_scenario_config(_lane_only())
        assert config["scenario"]["route_exclude"] == MAP_EXCLUSION_REF
        # The same list the expansion excludes from the route's keys.
        assert set(config["sweep"]["exclude"].values()) == {MAP_EXCLUSION_REF}
        # A document's own list on a built-in group is written in its place,
        # as it is in sweep.exclude.
        document = _lane_only()
        document.map.no_3d_model_lanelet_ids = [7, 11]
        pinned = build_scenario_config(document)
        assert pinned["scenario"]["route_exclude"] == [7, 11]
        assert pinned["sweep"]["exclude"] == {
            key: [7, 11] for key in ROUTE_EXCLUDED_KEYS
        }
        # Not for a scenario without a route, which has no search to keep off.
        assert "route_exclude" not in build_scenario_config(new_document())["scenario"]

    def test_a_composed_run_reads_the_map_groups_list(self, tmp_path: Path) -> None:
        """Composed on a built-in map group, the run's list is the group's."""
        from hydra import compose, initialize_config_dir
        from hydra.core.global_hydra import GlobalHydra

        from autoware_carla_scenario.authoring.hydra_config import (
            dump_scenario_config,
            map_group_no_3d_model_lanelet_ids,
        )
        from autoware_carla_scenario.registry import (
            register_conf_dir,
            unregister_conf_dir,
        )

        document = _lane_only()
        conf_dir = tmp_path / "conf"
        (conf_dir / "scenario").mkdir(parents=True)
        (conf_dir / "scenario" / f"{document.id}.yaml").write_text(
            dump_scenario_config(document), encoding="utf-8"
        )
        framework_conf = (
            Path(__file__).resolve().parents[2]
            / "src"
            / "autoware_carla_scenario"
            / "examples"
            / "conf"
        )
        register_conf_dir(conf_dir)
        try:
            GlobalHydra.instance().clear()
            with (
                registered_document(document),
                initialize_config_dir(
                    config_dir=str(framework_conf), version_base=None
                ),
            ):
                cfg = compose(
                    config_name="config",
                    overrides=[f"scenario={document.id}", "map=nishishinjuku"],
                )
                route_exclude = list(cfg.scenario.route_exclude)
        finally:
            GlobalHydra.instance().clear()
            unregister_conf_dir(conf_dir)
        expected = map_group_no_3d_model_lanelet_ids("nishishinjuku")
        assert expected and {3, 4, 41} <= set(expected)
        assert route_exclude == expected
        DeclarativeScenarioConfig(route_exclude=route_exclude)


class TestMaxMatchesCountsThePlacedMatches:
    """#4227: ``max_matches`` counts only the matches a case is made of.  A
    match the ego cannot be placed on (or one through an excluded lanelet)
    is skipped before the cap, and the search goes on to the next.

    On the crossroads the lane-only search finds ten matches; only the last,
    (501, 502), is longer than 100 m, so with the ego spawning 105 m along
    the route it is the only one the ego can be placed on, and the first
    found, (101, 102), is not."""

    def test_a_later_placeable_match_is_found(self, road: tuple[Any, Any]) -> None:
        cases = _expanded_routes(_lane_only(ego_spawn_s=105.0, max_matches=1), road, [])
        assert [c["scenario.route.lanelet_ids"] for c in cases] == ["[501,502]"]
        assert cases[0]["scenario.route.index"] == "0"
        assert cases[0]["scenario.route.case_count"] == "1"

    def test_an_unexpanded_run_finds_it_too(self, loaded: None) -> None:
        scenario = _unexpanded(_lane_only(ego_spawn_s=105.0, max_matches=1))
        scenario._prepare_route()
        match = scenario_route()
        assert match is not None and match.lanelet_ids == (501, 502)
        assert match.index == 0
        assert scenario._case_count == 1

    def test_an_excluded_match_does_not_use_up_the_cap(
        self, road: tuple[Any, Any]
    ) -> None:
        cases = _expanded_routes(_lane_only(max_matches=2), road, [102])
        assert [c["scenario.route.lanelet_ids"] for c in cases] == [
            "[111,112]",
            "[121,122]",
        ]

    @pytest.mark.parametrize("seed", [None, 0, 3, 11])
    @pytest.mark.parametrize("cap", [1, 2, 4, 7])
    def test_it_is_the_uncapped_list_placed_then_cut(
        self, road: tuple[Any, Any], seed: int | None, cap: int
    ) -> None:
        """The same as placing every match of an uncapped search and cutting
        that list: deterministic for a seed, the cap filled where the map
        has enough.  At 85 m, matches (201, 202) and (211, 212) are too
        short for the ego."""
        lanelet_map, graph = road

        def spec(max_matches: int) -> Any:
            document = _lane_only(ego_spawn_s=85.0, max_matches=max_matches, seed=seed)
            assert document.route is not None
            return parse_route_search(document.route.to_sweep_dict())

        everything = spec(1000)
        uncapped = placed_route_matches(
            everything, find_route_matches(everything, *road), *road
        )
        assert len(uncapped) == 8
        found = find_placed_route_matches(spec(cap), lanelet_map, graph)
        assert [p.match.lanelet_ids for p in found.placed] == [
            p.match.lanelet_ids for p in uncapped[:cap]
        ]
        assert [p.match.index for p in found.placed] == list(range(cap))
        assert [p.values for p in found.placed] == [
            {**p.values, "scenario.route.index": i}
            for i, p in enumerate(uncapped[:cap])
        ]
        again = find_placed_route_matches(spec(cap), lanelet_map, graph)
        assert [p.values for p in again.placed] == [p.values for p in found.placed]

    def test_accept_is_asked_no_further_than_it_has_to_be(
        self, road: tuple[Any, Any]
    ) -> None:
        document = _lane_only(max_matches=2)
        assert document.route is not None
        spec = parse_route_search(document.route.to_sweep_dict())
        asked: list[tuple[tuple[int, ...], int]] = []

        def accept(match: RouteMatch) -> bool:
            asked.append((match.lanelet_ids, match.index))
            return match.lanelet_ids[0] != 101

        matches = find_route_matches(spec, *road, accept=accept)
        assert [(m.lanelet_ids, m.index) for m in matches] == [
            ((111, 112), 0),
            ((121, 122), 1),
        ]
        # Each match is asked once, in order, with the index it gets.
        assert asked == [((101, 102), 0), ((111, 112), 0), ((121, 122), 1)]

    def test_without_accept_the_search_is_as_it_was(
        self, road: tuple[Any, Any]
    ) -> None:
        document = _lane_only(max_matches=3)
        assert document.route is not None
        spec = parse_route_search(document.route.to_sweep_dict())
        matches = find_route_matches(spec, *road)
        assert [(m.lanelet_ids, m.index) for m in matches] == [
            ((101, 102), 0),
            ((111, 112), 1),
            ((121, 122), 2),
        ]

    def test_no_placeable_match_still_expands_to_nothing(
        self, road: tuple[Any, Any], caplog: pytest.LogCaptureFixture
    ) -> None:
        import logging

        caplog.set_level(logging.WARNING)
        assert _expanded_routes(_lane_only(ego_spawn_s=125.0), road, []) == []
        # The search found matches: it is not the map having none.
        assert not any(
            "No route of the map matches" in r.getMessage() for r in caplog.records
        )


class TestTheRunPicksItsRoute:
    def test_unexpanded_it_searches_the_map(self, loaded: None) -> None:
        scenario = _scenario(_document())
        scenario._prepare_route()
        match = scenario_route()
        assert match is not None
        # The one signalised left turn of the crossroads.
        assert match.lanelet_ids == (rm.W_IN1, rm.W_IN2, rm.J[("W", "N")], rm.N_OUT)
        assert scenario._spawn_pose == _approx_pose(rm.W_IN1, 45.0)
        assert scenario.goal_pose == _approx_pose(rm.N_OUT, 38.0)
        # An ego the TrafficManager drives is handed the route as waypoints,
        # and turned at no junction: the route it follows goes through it.
        assert [p.lanelet_id for p in scenario.waypoint_poses] == [
            rm.W_IN2,
            rm.J[("W", "N")],
        ]
        assert not any(isinstance(a, TurnAction) for a in scenario._pre_tick_actions)

    def test_the_route_keeps_the_spawns_offset_and_heading(self, loaded: None) -> None:
        """The route places the ego along it; ``ego.spawn_t`` and
        ``ego.spawn_heading`` still say where across the lane and which way."""
        scenario = DeclarativeScenario(
            EgoConfig(
                spawn_location=SpawnTransform(
                    carla.Transform(carla.Location(x=0.0, y=0.0, z=0.0))
                )
            ),
            spawn_pose=Lanelet2Pose(lanelet_id=0, s=0.0, t=1.5, heading=0.25),
            config=DeclarativeScenarioConfig(),
            document=_document(),
        )
        scenario._prepare_route()
        assert scenario._spawn_pose == _approx_pose(rm.W_IN1, 45.0, 1.5, 0.25)

    def test_without_a_goal_the_ego_is_turned_at_each_junction(
        self, loaded: None
    ) -> None:
        """No goal, no RoutingAction: the route has nothing to be handed with."""
        raw = _raw()
        raw["route"]["ego_goal"] = False
        scenario = _scenario(ScenarioDocument.model_validate(raw))
        scenario._prepare_route()
        assert scenario.goal_pose is None
        assert scenario.waypoint_poses == []
        turns = [a for a in scenario._pre_tick_actions if isinstance(a, TurnAction)]
        assert [t.label for t in turns] == ["route_turn_0"]
        assert isinstance(turns[0]._condition, RouteProgressCondition)

    @pytest.mark.parametrize(
        ("spawn_s", "turns"),
        [
            (5.0, ["route_turn_0"]),
            # In the junction (it spans route s 60 to 78.5): the
            # TrafficManager is on its way through it already.
            (62.0, []),
            # At its entry, as good as in it.
            (60.0, []),
            # Past it.
            (90.0, []),
        ],
    )
    def test_without_a_goal_no_turn_is_armed_behind_the_spawn(
        self, loaded: None, spawn_s: float, turns: list[str]
    ) -> None:
        """A turn is taken at the next junction: one behind the spawn would be
        taken at the junction after it (#3454)."""
        raw = _raw()
        raw["route"]["ego_goal"] = False
        raw["route"]["ego_spawn_s"] = spawn_s
        scenario = _scenario(ScenarioDocument.model_validate(raw))
        scenario._prepare_route()
        found = [a for a in scenario._pre_tick_actions if isinstance(a, TurnAction)]
        assert [t.label for t in found] == turns

    @pytest.mark.parametrize(
        ("spawn", "turns"),
        [
            (Lanelet2Pose(rm.W_IN1, 45.0), ["route_turn_0"]),
            (Lanelet2Pose(rm.J[("W", "N")], 2.0), []),
            (Lanelet2Pose(rm.N_OUT, 3.0), []),
            # Not on the map: armed from the route's start, as before.
            (Lanelet2Pose(0, 0.0), ["route_turn_0"]),
        ],
    )
    def test_expanded_without_a_goal_the_spawn_pose_says_where_it_starts(
        self,
        loaded: None,
        road: tuple[Any, Any],
        spawn: Lanelet2Pose,
        turns: list[str],
    ) -> None:
        """The spawn an expansion wrote is a lanelet pose: its route s is
        measured on the route (#3454)."""
        raw = _raw()
        raw["route"]["ego_goal"] = False
        document = ScenarioDocument.model_validate(raw)
        assert document.route is not None
        (match,) = find_route_matches(
            parse_route_search(document.route.to_sweep_dict()), *road
        )
        scenario = DeclarativeScenario(
            EgoConfig(
                spawn_location=SpawnTransform(
                    carla.Transform(carla.Location(x=0.0, y=0.0, z=0.0))
                )
            ),
            spawn_pose=spawn,
            config=DeclarativeScenarioConfig(route=match.to_config()),
            document=document,
        )
        scenario._prepare_route()
        found = [a for a in scenario._pre_tick_actions if isinstance(a, TurnAction)]
        assert [t.label for t in found] == turns

    def test_an_ego_that_stops_on_the_way(self, loaded: None) -> None:
        """#3528: routed to its stop first, and on to its goal once it has
        stood there its dwell."""
        from autoware_carla_scenario.actions import RoutingAction
        from autoware_carla_scenario.conditions import AndCondition

        raw = _raw()
        raw["route"]["ego_stops"] = [
            {"anchor": "junction:0:entry", "ds": -10, "offset": -1.0, "dwell_s": 8}
        ]
        scenario = _scenario(ScenarioDocument.model_validate(raw))
        scenario._prepare_route()
        # The stop is the goal it is first handed, 1 m towards the kerb, and
        # the route's lanelets up to it its waypoints.
        stop = scenario.goal_pose
        assert stop is not None and stop.lanelet_id == rm.W_IN2
        assert stop.t == pytest.approx(-1.0)
        assert [p.lanelet_id for p in scenario.waypoint_poses] == []
        (depart,) = [
            a for a in scenario._pre_tick_actions if isinstance(a, RoutingAction)
        ]
        assert depart.label == "ego_stop_0_depart"
        assert depart._goal == _approx_pose(rm.N_OUT, 38.0)
        assert [p.lanelet_id for p in depart._waypoints] == [rm.J[("W", "N")]]
        assert isinstance(depart._condition, AndCondition)
        assert [c.label for c in depart._condition._conditions] == [
            "ego_stop_0_reached",
            "ego_stop_0_not_passed",
            "ego_stop_0_dwell",
        ]

    def test_stops_out_of_order_are_refused(self, loaded: None) -> None:
        raw = _raw()
        raw["route"]["ego_stops"] = [
            {"anchor": "junction:0:entry", "ds": -5},
            {"anchor": "junction:0:entry", "ds": -15},
        ]
        with pytest.raises(ValueError, match="in order along the route"):
            _scenario(ScenarioDocument.model_validate(raw))._prepare_route()

    @pytest.mark.parametrize(
        "stop",
        [
            # Behind the spawn (route s 45): the ego's first goal would be
            # behind it, and it would never depart (#3544).
            {"anchor": "start", "ds": 2, "dwell_s": 5},
            # At the spawn: not ahead of it, as a stop at another stop is not.
            {"anchor": "start", "ds": 45, "dwell_s": 5},
        ],
    )
    def test_a_stop_not_ahead_of_the_spawn_is_refused(
        self, loaded: None, stop: dict[str, Any]
    ) -> None:
        raw = _raw()
        raw["route"]["ego_spawn_s"] = 45.0
        raw["route"]["ego_stops"] = [stop]
        with pytest.raises(
            ValueError,
            match=r"ahead of the ego's spawn .*: start \+\d+ m "
            r"\(route s \d+\.\d m\); spawn route s 45\.0 m",
        ):
            _scenario(ScenarioDocument.model_validate(raw))._prepare_route()

    def test_a_stop_left_at_the_defaults_is_at_the_default_spawn(
        self, loaded: None
    ) -> None:
        """``ego_spawn_s`` 0 and a stop at ``anchor: null``, ``ds: 0``: the
        stop is at the spawn, and refused (docs/logical_scenarios.md)."""
        raw = _raw()
        raw["route"]["ego_spawn_s"] = 0.0
        raw["route"]["ego_stops"] = [{}]
        with pytest.raises(
            ValueError, match=r"start \+0 m \(route s 0\.0 m\); spawn route s 0\.0 m"
        ):
            _scenario(ScenarioDocument.model_validate(raw))._prepare_route()

    def test_a_ds_clamped_to_the_routes_start_is_reported_as_authored(
        self, loaded: None
    ) -> None:
        raw = _raw()
        raw["route"]["ego_spawn_s"] = 10.0
        raw["route"]["ego_stops"] = [{"ds": -20}]
        with pytest.raises(ValueError, match=r"start -20 m \(route s 0\.0 m\)"):
            _scenario(ScenarioDocument.model_validate(raw))._prepare_route()

    def test_a_stop_just_ahead_of_the_spawn_is_taken(self, loaded: None) -> None:
        raw = _raw()
        raw["route"]["ego_spawn_s"] = 45.0
        raw["route"]["ego_stops"] = [{"anchor": "start", "ds": 46, "dwell_s": 5}]
        scenario = _scenario(ScenarioDocument.model_validate(raw))
        scenario._prepare_route()
        # Route s 46, a metre ahead of the spawn: the ego's first goal.
        assert scenario.goal_pose == _approx_pose(rm.W_IN2, 36.0)

    @pytest.mark.parametrize(
        "stops",
        [
            # #4102: the first stop became the goal, and the next setup()
            # planned the stops towards it.
            [{"anchor": "junction:0:entry", "ds": -10, "dwell_s": 8}],
            [
                {"anchor": "junction:0:entry", "ds": -15, "dwell_s": 3},
                {"anchor": "junction:0:entry", "ds": -5, "dwell_s": 3},
            ],
            # No stops: the route's own goal and waypoints, each time.
            None,
        ],
    )
    @pytest.mark.parametrize("expanded", [False, True])
    def test_every_setup_lays_the_same_route(
        self,
        loaded: None,
        road: tuple[Any, Any],
        stops: list[dict[str, Any]] | None,
        expanded: bool,
    ) -> None:
        """#4102: the ego config outlasts an attempt, so a retry or a re-run
        of the same scenario object -- the runner resets its registrations
        before each -- lays the route the first attempt laid: the same spawn,
        goal, waypoints and stops."""
        from autoware_carla_scenario.actions import RoutingAction
        from autoware_carla_scenario.route import active

        raw = _raw()
        if stops is not None:
            raw["route"]["ego_stops"] = stops
        document = ScenarioDocument.model_validate(raw)
        if expanded:
            # The match, spawn and goal an expansion writes, as the Hydra
            # config hands them in.
            assert document.route is not None
            (match,) = find_route_matches(
                parse_route_search(document.route.to_sweep_dict()), *road
            )
            scenario = DeclarativeScenario(
                EgoConfig(
                    spawn_location=SpawnTransform(
                        carla.Transform(carla.Location(x=0.0, y=0.0, z=0.0))
                    )
                ),
                spawn_pose=Lanelet2Pose(rm.W_IN1, 41.0),
                config=DeclarativeScenarioConfig(route=match.to_config()),
                document=document,
            )
            scenario.goal_pose = Lanelet2Pose(rm.N_OUT, 38.0)
        else:
            scenario = _scenario(document)

        def attempt() -> tuple[Any, ...]:
            scenario._reset_registrations()
            scenario._prepare_route()
            departs = [
                (a.label, a._goal, list(a._waypoints))
                for a in scenario._pre_tick_actions
                if isinstance(a, RoutingAction)
            ]
            return (
                scenario._spawn_pose,
                scenario.goal_pose,
                list(scenario.waypoint_poses),
                active._EGO_STOPS,
                departs,
            )

        first = attempt()
        assert first[1] is not None
        if stops is not None:
            # The ego is first sent to its first stop, and on from each.
            assert first[1] == first[3][0]
            assert len(first[4]) == len(stops)
        else:
            assert first[3] == () and first[4] == []
        assert attempt() == first
        assert attempt() == first

    @pytest.mark.parametrize(
        ("spawn", "refused"),
        [
            # Route s 45 (the route starts 40 m into W_IN1).
            (Lanelet2Pose(rm.W_IN2, 35.0), True),
            # Route s 1, a metre behind the stop.
            (Lanelet2Pose(rm.W_IN1, 41.0), False),
            # Not on the map: only the stops' order is checked.
            (Lanelet2Pose(0, 0.0), False),
        ],
    )
    def test_expanded_a_stop_behind_the_spawn_pose_is_refused(
        self,
        loaded: None,
        road: tuple[Any, Any],
        spawn: Lanelet2Pose,
        refused: bool,
    ) -> None:
        """The spawn an expansion wrote is measured on the route (#3544)."""
        raw = _raw()
        raw["route"]["ego_stops"] = [{"anchor": "start", "ds": 2, "dwell_s": 5}]
        document = ScenarioDocument.model_validate(raw)
        assert document.route is not None
        (match,) = find_route_matches(
            parse_route_search(document.route.to_sweep_dict()), *road
        )
        scenario = DeclarativeScenario(
            EgoConfig(
                spawn_location=SpawnTransform(
                    carla.Transform(carla.Location(x=0.0, y=0.0, z=0.0))
                )
            ),
            spawn_pose=spawn,
            config=DeclarativeScenarioConfig(route=match.to_config()),
            document=document,
        )
        scenario.goal_pose = Lanelet2Pose(rm.N_OUT, 38.0)
        if refused:
            with pytest.raises(ValueError, match="ahead of the ego's spawn"):
                scenario._prepare_route()
        else:
            scenario._prepare_route()
            # Route s 2: the ego's first goal.
            assert scenario.goal_pose == _approx_pose(rm.W_IN1, 42.0)

    def test_a_spawn_off_the_map_is_not_named_in_the_refusal(
        self, loaded: None, road: tuple[Any, Any]
    ) -> None:
        """A spawn the route cannot measure is not checked against, nor said
        to be: only the stops' order is refused."""
        raw = _raw()
        raw["route"]["ego_stops"] = [
            {"anchor": "junction:0:entry", "ds": -5},
            {"anchor": "junction:0:entry", "ds": -15},
        ]
        document = ScenarioDocument.model_validate(raw)
        assert document.route is not None
        (match,) = find_route_matches(
            parse_route_search(document.route.to_sweep_dict()), *road
        )
        scenario = DeclarativeScenario(
            EgoConfig(
                spawn_location=SpawnTransform(
                    carla.Transform(carla.Location(x=0.0, y=0.0, z=0.0))
                )
            ),
            spawn_pose=Lanelet2Pose(0, 0.0),
            config=DeclarativeScenarioConfig(route=match.to_config()),
            document=document,
        )
        scenario.goal_pose = Lanelet2Pose(rm.N_OUT, 38.0)
        with pytest.raises(ValueError) as refused:
            scenario._prepare_route()
        message = str(refused.value)
        assert "in order along the route, before the ego's goal" in message
        assert "spawn" not in message
        assert "junction:0:entry -5 m" in message

    def test_without_a_goal_the_ego_does_not_stop(
        self, loaded: None, caplog: pytest.LogCaptureFixture
    ) -> None:
        raw = _raw()
        raw["route"]["ego_goal"] = False
        raw["route"]["ego_stops"] = [{"anchor": "junction:0:entry", "ds": -10}]
        scenario = _scenario(ScenarioDocument.model_validate(raw))
        scenario._prepare_route()
        assert scenario.goal_pose is None
        assert "ego_stops needs a goal" in caplog.text

    def test_expanded_it_takes_the_match_it_was_given(
        self, loaded: None, road: tuple[Any, Any]
    ) -> None:
        document = _document()
        assert document.route is not None
        (match,) = find_route_matches(
            parse_route_search(document.route.to_sweep_dict()), *road
        )
        scenario = _scenario(document, match.to_config())
        scenario._prepare_route()
        given = scenario_route()
        assert given is not None and given.lanelet_ids == match.lanelet_ids
        # The spawn and the goal came through the ego's own keys.
        assert scenario._spawn_pose == Lanelet2Pose(0, 0.0)

    @pytest.mark.parametrize(
        ("case_count", "expected"),
        [(None, 0), (0, 0), (3, 3), (3.0, 3), ("3", 3)],
    )
    def test_the_case_count_an_expansion_wrote_is_read(
        self, loaded: None, road: tuple[Any, Any], case_count: Any, expected: int
    ) -> None:
        document = _document()
        assert document.route is not None
        (match,) = find_route_matches(
            parse_route_search(document.route.to_sweep_dict()), *road
        )
        scenario = _scenario(document, {**match.to_config(), "case_count": case_count})
        scenario._prepare_route()
        assert scenario._case_count == expected

    @pytest.mark.parametrize(
        ("case_count", "message"),
        [
            # int() truncated these, and read true as 1 (#2143).
            (2.5, "2.5"),
            (True, "True"),
            (False, "False"),
            ("x", "'x'"),
            ("", "''"),
            ([], "[]"),
        ],
    )
    def test_a_case_count_that_is_no_whole_number_is_refused(
        self, loaded: None, road: tuple[Any, Any], case_count: Any, message: str
    ) -> None:
        document = _document()
        assert document.route is not None
        (match,) = find_route_matches(
            parse_route_search(document.route.to_sweep_dict()), *road
        )
        scenario = _scenario(document, {**match.to_config(), "case_count": case_count})
        with pytest.raises(ValueError) as refused:
            scenario._prepare_route()
        assert str(refused.value) == (
            f"scenario.route.case_count must be a whole number, got {message}"
        )

    def test_a_negative_case_count_is_refused(
        self, loaded: None, road: tuple[Any, Any]
    ) -> None:
        document = _document()
        assert document.route is not None
        (match,) = find_route_matches(
            parse_route_search(document.route.to_sweep_dict()), *road
        )
        scenario = _scenario(document, {**match.to_config(), "case_count": -1})
        with pytest.raises(ValueError) as refused:
            scenario._prepare_route()
        assert str(refused.value) == "scenario.route.case_count must be >= 0, got -1"

    def test_an_autoware_ego_gets_the_route_as_waypoints(
        self, loaded: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            DeclarativeScenario, "ego_requires_goal", property(lambda self: True)
        )
        scenario = _scenario(_document())
        scenario._prepare_route()
        assert [p.lanelet_id for p in scenario.waypoint_poses] == [
            rm.W_IN2,
            rm.J[("W", "N")],
        ]
        assert not any(isinstance(a, TurnAction) for a in scenario._pre_tick_actions)

    def test_a_map_without_the_route(self, loaded: None) -> None:
        raw = _raw()
        raw["route"]["segments"][1]["crosswalk_exit"] = "yes"
        with pytest.raises(ValueError, match="no route of this map matches"):
            _scenario(ScenarioDocument.model_validate(raw))._prepare_route()

    def test_a_match_index_past_the_matches(self, loaded: None) -> None:
        raw = _raw()
        raw["route"]["match_index"] = 3
        with pytest.raises(ValueError, match="has 1 matching route"):
            _scenario(ScenarioDocument.model_validate(raw))._prepare_route()

    def test_a_document_without_a_route_clears_the_last_one(self, loaded: None) -> None:
        _scenario(_document())._prepare_route()
        assert scenario_route() is not None
        raw = _raw()
        del raw["route"]
        for action in raw["actions"]:
            action["params"]["path_source"] = "vertices"
            action["params"]["vertices"] = [[0, 0], [1, 0]]
            action["params"].pop("route_pose", None)
            action.pop("trigger")
            action.pop("advance_conditions", None)
        raw["assertions"]["pass"] = [
            {"type": "elapsed_time", "params": {"duration_seconds": 5}}
        ]
        for entity in raw["entities"]:
            entity.setdefault("spawn", {})["lanelet_id"] = rm.W_IN1
        _scenario(ScenarioDocument.model_validate(raw))._prepare_route()
        assert scenario_route() is None


#: The trigger docs/logical_scenarios.md writes for a road user that reacts
#: to the bus pulling out of its stop (#4138).
_DEPARTED = {
    "type": "action_state",
    "params": {"action": "ego_stop_0_depart", "state": "completeState"},
}


def _waits_on_the_departure(*, stops: bool = True) -> dict[str, Any]:
    """The logical document, its oncoming car spawned once the ego has
    pulled out of its stop."""
    raw = _raw()
    if stops:
        raw["route"]["ego_stops"] = [
            {"anchor": "junction:0:entry", "ds": -40, "dwell_s": 15}
        ]
    (enters,) = [a for a in raw["actions"] if a["id"] == "oncoming_enters"]
    enters["trigger"] = copy.deepcopy(_DEPARTED)
    raw["assertions"]["fail"].append(copy.deepcopy(_DEPARTED))
    return raw


class TestAnEgoStopsDepartureIsAnAction:
    """#4138: each ego stop's re-route is an action a condition can name."""

    def test_the_documented_trigger_is_valid(self) -> None:
        report = validate_document(
            ScenarioDocument.model_validate(_waits_on_the_departure())
        )
        assert report.ok, report.errors

    def test_one_per_stop(self) -> None:
        raw = _waits_on_the_departure()
        raw["route"]["ego_stops"].append(
            {"anchor": "junction:0:entry", "ds": -20, "dwell_s": 5}
        )
        raw["assertions"]["fail"][-1]["params"]["action"] = "ego_stop_1_depart"
        assert validate_document(ScenarioDocument.model_validate(raw)).ok
        raw["assertions"]["fail"][-1]["params"]["action"] = "ego_stop_2_depart"
        assert _messages(ScenarioDocument.model_validate(raw)) == [
            "Action references unknown action 'ego_stop_2_depart'."
        ]

    def test_without_the_stop_it_is_unknown(self) -> None:
        document = ScenarioDocument.model_validate(_waits_on_the_departure(stops=False))
        assert (
            _messages(document)
            == ["Action references unknown action 'ego_stop_0_depart'."] * 2
        )

    def test_a_document_action_of_its_id_is_refused(self) -> None:
        raw = _waits_on_the_departure()
        (enters,) = [a for a in raw["actions"] if a["id"] == "oncoming_enters"]
        enters["id"] = "ego_stop_0_depart"
        enters["trigger"] = {
            "type": "route_progress",
            "params": {"value": -40, "anchor": "junction:0:entry"},
        }
        report = validate_document(ScenarioDocument.model_validate(raw))
        assert [(i.path, i.message) for i in report.errors] == [
            (
                "actions[3].id",
                "Action id 'ego_stop_0_depart' is the id of the ego's departure "
                "from one of route.ego_stops, which an action_state condition "
                "names. Give the action another id.",
            )
        ]
        # Without the stop, the id is the document's own to give.
        del raw["route"]["ego_stops"]
        raw["assertions"]["fail"].pop()
        assert validate_document(ScenarioDocument.model_validate(raw)).ok

    def _set_up(self, raw: dict[str, Any]) -> DeclarativeScenario:
        from autoware_carla_scenario.coordinate import OpenDrivePose

        scenario = _scenario(ScenarioDocument.model_validate(raw))
        scenario._setup_ego_spawn = lambda: OpenDrivePose(  # type: ignore[method-assign]
            road_id="1", lane_id=-1, s=0.0
        )
        scenario._spawn_npcs = lambda: None  # type: ignore[method-assign]
        # As the runner does before each attempt.
        scenario._reset_registrations()
        scenario.setup()
        return scenario

    def _waiting(self, scenario: DeclarativeScenario) -> Any:
        from autoware_carla_scenario.conditions import ActionStateCondition

        (waiting,) = [
            c for c in scenario._fail_conditions if isinstance(c, ActionStateCondition)
        ]
        return waiting

    def test_a_condition_on_it_holds_once_the_ego_has_departed(
        self, loaded: None
    ) -> None:
        from autoware_carla_scenario.action_state import ActionState
        from autoware_carla_scenario.conditions import ActionStateCondition

        scenario = self._set_up(_waits_on_the_departure())
        (depart,) = [
            a for a in scenario._pre_tick_actions if a.label == "ego_stop_0_depart"
        ]
        assert isinstance(depart, RoutingAction)
        waiting = self._waiting(scenario)
        # The departure itself, the one the run ticks, under its id.
        assert waiting._actions["ego_stop_0_depart"] is depart
        world = SimpleNamespace()
        assert waiting.check(world, 1.0) is None  # Standing at its stop.
        depart._lifecycle = ActionState.COMPLETE
        held = waiting.check(world, 20.0)
        assert held is not None and held.passed
        # The spawn card's trigger reads the same mapping.
        (enters,) = [
            a
            for a in scenario.registered_actions()
            if isinstance(a, SpawnAction) and a.label == "spawn:oncoming_enters"
        ]
        trigger = enters._condition
        assert isinstance(trigger, ActionStateCondition)
        assert trigger._actions is waiting._actions

    def test_every_setup_publishes_that_setups_departure(self, loaded: None) -> None:
        scenario = self._set_up(_waits_on_the_departure())
        first = self._waiting(scenario)._actions["ego_stop_0_depart"]
        scenario._reset_registrations()
        scenario.setup()
        again = self._waiting(scenario)._actions["ego_stop_0_depart"]
        assert again is not first
        assert again in scenario._pre_tick_actions

    def test_without_a_goal_it_never_starts(self, loaded: None) -> None:
        from autoware_carla_scenario.action_state import ActionState

        raw = _waits_on_the_departure()
        raw["route"]["ego_goal"] = False
        scenario = self._set_up(raw)
        assert not any(
            a.label.startswith("ego_stop_") for a in scenario._pre_tick_actions
        )
        actions = self._waiting(scenario)._actions
        assert actions["ego_stop_0_depart"].state is ActionState.STANDBY


class _Located:
    """An actor standing at a CARLA point."""

    def get_transform(self) -> Any:
        return carla.Transform(carla.Location(x=0.0, y=0.0, z=0.0))


def _two_junctions() -> RouteMatch:
    """A route turning left at route s 50-70 and right at 110-130."""
    return RouteMatch(
        (1, 2, 3, 4, 5),
        0.0,
        10.0,
        (
            RouteSegmentMatch("lane", 0.0, 50.0, (1,)),
            RouteSegmentMatch("junction", 50.0, 70.0, (2,), "left"),
            RouteSegmentMatch("lane", 70.0, 110.0, (3,)),
            RouteSegmentMatch("junction", 110.0, 130.0, (4,), "right"),
            RouteSegmentMatch("lane", 130.0, 160.0, (5,)),
        ),
    )


def test_the_route_s_of_a_lanelet_pose(road: tuple[Any, Any]) -> None:
    """On the route, the inverse of locate(); beside it, where it is abreast of."""
    from autoware_carla_scenario.route.frame import RouteFrame

    document = _document()
    assert document.route is not None
    (match,) = find_route_matches(
        parse_route_search(document.route.to_sweep_dict()), *road
    )
    frame = RouteFrame(match, *road)
    for s in (0.0, 5.0, 61.0, 100.0):
        assert frame.route_s_of(*frame.locate(s)) == pytest.approx(s)
    # Before the route's start, clamped to it.
    assert frame.route_s_of(rm.W_IN1, 0.0) == 0.0
    # The straight way through the junction, 2 m in: abreast of the left turn.
    assert frame.route_s_of(rm.J[("W", "E")], 2.0) == pytest.approx(62.0, abs=0.5)
    with pytest.raises(ValueError, match="no lanelet 0"):
        frame.route_s_of(0, 0.0)


class TestRouteTurnsAheadOfTheSpawn:
    """An ego with no goal is turned at the route's junctions ahead of its
    spawn only, each turn armed once it is past the junction before (#3454)."""

    @pytest.fixture
    def progress(self, monkeypatch: pytest.MonkeyPatch) -> list[float]:
        """The ego's route s, as ``progress[0]``, for the turns' conditions."""
        from autoware_carla_scenario.conditions import route_progress
        from autoware_carla_scenario.route import active

        at = [0.0]
        match = _two_junctions()
        monkeypatch.setattr(active, "scenario_route", lambda: match)
        monkeypatch.setattr(active, "scenario_anchor_s", lambda anchor: 0.0)
        monkeypatch.setattr(
            route_progress, "find_actor_by_role_name", lambda *_: _Located()
        )
        monkeypatch.setattr(
            route_progress,
            "route_s_of_carla_point",
            lambda *_args, **_kw: (at[0], 0.0),
        )
        monkeypatch.setattr(route_progress, "route_below", lambda *_: 0.0)
        return at

    @staticmethod
    def _turns(spawn_s: float) -> list[TurnAction]:
        registered: list[Any] = []
        stub = SimpleNamespace(
            ego_requires_goal=False,
            goal_pose=None,
            waypoint_poses=[],
            register_pre_tick=registered.append,
        )
        DeclarativeScenario._send_ego_along(
            stub,  # type: ignore[arg-type]
            _two_junctions(),
            spawn_s,
        )
        return [a for a in registered if isinstance(a, TurnAction)]

    @staticmethod
    def _armed(turns: list[TurnAction], s: float, at: list[float]) -> list[str]:
        """The directions of the turns whose condition holds at route s *s*."""
        at[0] = s
        world: Any = None
        return [
            t._direction.value
            for t in turns
            if t._condition is not None and t._condition.check(world, 0.0) is not None
        ]

    def test_spawned_before_every_junction_both_are_turned(
        self, progress: list[float]
    ) -> None:
        turns = self._turns(0.0)
        assert [t.label for t in turns] == ["route_turn_0", "route_turn_1"]
        # Junction 0 is within the lookahead from the start, junction 1 from
        # junction 0's exit.
        assert self._armed(turns, 0.0, progress) == ["left"]
        assert self._armed(turns, 69.0, progress) == ["left"]
        assert self._armed(turns, 70.0, progress) == ["left", "right"]

    def test_spawned_past_junction_0_only_junction_1_is_turned(
        self, progress: list[float]
    ) -> None:
        turns = self._turns(80.0)
        assert [t.label for t in turns] == ["route_turn_1"]
        # The first tick turns it right, at junction 1, and only that: no
        # second turn fights it for the lateral control.
        assert self._armed(turns, 80.0, progress) == ["right"]

    def test_spawned_in_junction_0_only_junction_1_is_turned(
        self, progress: list[float]
    ) -> None:
        turns = self._turns(60.0)
        assert [t.label for t in turns] == ["route_turn_1"]
        # Armed once out of junction 0: the turn means the junction after
        # the one the ego is in, and is not asked before it is out.
        assert self._armed(turns, 60.0, progress) == []
        assert self._armed(turns, 70.0, progress) == ["right"]

    def test_spawned_past_every_junction_none_is_turned(
        self, progress: list[float]
    ) -> None:
        assert self._turns(140.0) == []


# ---------------------------------------------------------------------------
# The editor
# ---------------------------------------------------------------------------


def test_the_documented_example_is_a_valid_document() -> None:
    """docs/logical_scenarios.md's full example is the transpiler's reference."""
    docs = Path(__file__).resolve().parents[2] / "docs" / "logical_scenarios.md"
    text = docs.read_text(encoding="utf-8")
    block = text.split("```yaml\n", 1)[1].split("```", 1)[0]
    document = ScenarioDocument.model_validate(yaml.safe_load(block))
    report = validate_document(document)
    assert report.ok, report.errors
    assert not report.warnings, report.warnings
    compile_document(document)


def test_a_match_index_the_search_never_returns() -> None:
    raw = _raw()
    raw["route"]["max_matches"] = 2
    raw["route"]["match_index"] = 2
    messages = _messages(ScenarioDocument.model_validate(raw))
    assert any("can never be taken" in m for m in messages)


class _OpenRoad:
    """A CARLA map with no junction: every point of a route is kept."""

    def get_waypoint(self, location: Any) -> None:
        return None


class _OpenWorld:
    def get_map(self) -> _OpenRoad:
        return _OpenRoad()


class _RouteTM:
    def __init__(self) -> None:
        self.paths: list[tuple[Any, list[Any]]] = []

    def set_path(self, actor: Any, path: list[Any]) -> None:
        self.paths.append((actor, path))

    def auto_lane_change(self, actor: Any, enabled: bool) -> None:
        self.lane_changes = enabled


class _RouteClient:
    def __init__(self, tm: _RouteTM) -> None:
        self._tm = tm

    def get_trafficmanager(self, port: int) -> _RouteTM:
        return self._tm


class TestABackendDrivenEgoFollowsTheRoute:
    """``BackendDriven.route_to`` hands the ego's traffic backend the whole route."""

    @staticmethod
    def _ego() -> tuple[Any, _RouteTM]:
        from autoware_carla_scenario.entity.ego import EgoVehicle

        ego = EgoVehicle()
        ego._vehicle = SimpleNamespace(id=1)  # type: ignore[assignment]
        tm = _RouteTM()
        ego.set_client(_RouteClient(tm))  # type: ignore[arg-type]
        return ego, tm

    def test_through_the_waypoints_to_the_goal(self, loaded: None) -> None:
        from autoware_carla_scenario.coordinate.transform import (
            to_carla_location,
            to_carla_world,
        )
        from autoware_carla_scenario.traffic.traffic_manager import ROUTE_POINT_STEP_M

        ego, tm = self._ego()
        start = Lanelet2Pose(lanelet_id=rm.W_IN1, s=45.0)
        goal = Lanelet2Pose(lanelet_id=rm.N_OUT, s=38.0)

        ego.route_to(
            _OpenWorld(),  # type: ignore[arg-type]
            goal,
            initial_pose=to_carla_world(start),
            waypoints=[
                Lanelet2Pose(rm.W_IN2, 0.0),
                Lanelet2Pose(rm.J[("W", "N")], 0.0),
            ],
        )

        ((_actor, path),) = tm.paths
        # A step ahead of where it stands: a point behind it would never be
        # reached, and the TrafficManager would wait on it.
        ahead = to_carla_location(Lanelet2Pose(rm.W_IN1, 45.0 + ROUTE_POINT_STEP_M))
        assert path[0].distance(ahead) < 1e-6
        assert path[-1].distance(to_carla_location(goal)) < 1e-6
        steps = [a.distance(b) for a, b in zip(path, path[1:])]
        assert max(steps) <= ROUTE_POINT_STEP_M + 1e-6
        # The left turn: it ends on the N road, never having gone east or south.
        assert abs(path[-1].x) < 3.5 and -path[-1].y > 10.0
        assert all(p.x < 12.0 and -p.y > -12.0 for p in path)

    def test_a_route_that_cannot_be_planned_sends_nothing(
        self, loaded: None, caplog: pytest.LogCaptureFixture
    ) -> None:
        from autoware_carla_scenario.coordinate.transform import to_carla_world

        ego, tm = self._ego()
        with caplog.at_level("WARNING"):
            ego.route_to(
                _OpenWorld(),  # type: ignore[arg-type]
                Lanelet2Pose(lanelet_id=rm.ONE_WAY1, s=0.0),
                initial_pose=to_carla_world(Lanelet2Pose(rm.W_IN1, 45.0)),
            )
        assert tm.paths == []
        assert "no route to follow" in caplog.text


class _StandingActor:
    """An NPC's actor where the route starts, read when no initial pose is given."""

    #: In the world: not taken for a destroyed actor (#4498).
    is_alive = True

    def __init__(self, transform: Any) -> None:
        self._transform = transform
        self.id = 2

    def get_transform(self) -> Any:
        return self._transform


class TestAnNpcVehicleFollowsTheRoute:
    """The same route_to, on an NPC the traffic backend drives."""

    @staticmethod
    def _npc() -> tuple[Any, _RouteTM]:
        from autoware_carla_scenario.coordinate.transform import to_carla_world
        from autoware_carla_scenario.entity import (
            SpawnPointIndex,
            VehicleEntity,
            VehicleEntityConfig,
        )

        npc = VehicleEntity(
            VehicleEntityConfig(role_name="npc1", spawn_location=SpawnPointIndex(0))
        )
        npc._vehicle = _StandingActor(  # type: ignore[assignment]
            to_carla_world(Lanelet2Pose(rm.W_IN1, 45.0)).to_carla_transform()
        )
        tm = _RouteTM()
        npc.set_client(_RouteClient(tm))  # type: ignore[arg-type]
        return npc, tm

    def test_from_where_its_actor_is_through_the_waypoints(self, loaded: None) -> None:
        from autoware_carla_scenario.coordinate.transform import (
            to_carla_location,
        )

        npc, tm = self._npc()
        goal = Lanelet2Pose(lanelet_id=rm.N_OUT, s=38.0)

        npc.route_to(
            _OpenWorld(),  # type: ignore[arg-type]
            goal,
            waypoints=[Lanelet2Pose(rm.J[("W", "N")], 0.0)],
        )

        from autoware_carla_scenario.traffic.traffic_manager import ROUTE_POINT_STEP_M

        ((actor, path),) = tm.paths
        assert actor is npc.actor
        # Measured from where its actor is, exactly, not from a centreline vertex.
        ahead = Lanelet2Pose(rm.W_IN1, 45.0 + ROUTE_POINT_STEP_M)
        assert path[0].distance(to_carla_location(ahead)) < 0.05
        assert path[-1].distance(to_carla_location(goal)) < 1e-6
        assert abs(path[-1].x) < 3.5 and -path[-1].y > 10.0

    def test_its_lane_changes_come_back_when_the_route_ends(self, loaded: None) -> None:
        """The route turns its TrafficManager lane changes off; ending it
        (what a RoutingAction does on arrival) turns them back on (#1100)."""
        npc, tm = self._npc()
        npc.route_to(
            _OpenWorld(),  # type: ignore[arg-type]
            Lanelet2Pose(lanelet_id=rm.N_OUT, s=38.0),
            waypoints=[Lanelet2Pose(rm.J[("W", "N")], 0.0)],
        )
        assert tm.lane_changes is False
        npc.end_route(_OpenWorld())  # type: ignore[arg-type]
        assert tm.lane_changes is True

    def test_a_routing_action_on_the_npc_reaches_it(
        self, loaded: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """What a document's Set Goal card on an NPC builds, executed."""
        from autoware_carla_scenario.actions.routing import RoutingAction
        from autoware_carla_scenario.entity import registry

        npc, tm = self._npc()
        monkeypatch.setattr(registry, "_VEHICLES", {})
        monkeypatch.setattr(registry, "_PEDESTRIANS", {})
        registry.register_entity("npc1", npc)

        RoutingAction(
            "npc1",
            Lanelet2Pose(lanelet_id=rm.N_OUT, s=38.0),
            waypoints=[Lanelet2Pose(rm.J[("W", "N")], 0.0)],
        ).execute(_OpenWorld())  # type: ignore[arg-type]

        assert len(tm.paths) == 1


class _StandingWalker:
    def __init__(self, transform: Any) -> None:
        self._transform = transform

    def get_transform(self) -> Any:
        return self._transform


class _WalkingWalker:
    """A walker actor that stands where it is put and records its controls."""

    def __init__(self, transform: Any) -> None:
        self._transform = transform
        self.controls: list[Any] = []

    def get_transform(self) -> Any:
        return self._transform

    def apply_control(self, control: Any) -> None:
        self.controls.append(control)


class TestAPedestrianWalksTheRoute:
    """PedestrianEntity.route_to lays the walk out; walk_on walks it."""

    @staticmethod
    def _walker(at: Lanelet2Pose) -> Any:
        from autoware_carla_scenario.coordinate.transform import to_carla_world
        from autoware_carla_scenario.entity import (
            PedestrianEntity,
            PedestrianEntityConfig,
            SpawnTransform,
        )

        walker = PedestrianEntity(
            PedestrianEntityConfig(
                role_name="walker1", spawn_location=SpawnTransform(carla.Transform())
            )
        )
        walker._walker = _WalkingWalker(  # type: ignore[assignment]
            to_carla_world(at).to_carla_transform()
        )
        return walker

    def test_with_no_walkable_way_a_leg_is_straight(self, loaded: None) -> None:
        """The crosswalks of the crossroads join nothing: the leg is straight."""
        from autoware_carla_scenario.coordinate.transform import to_carla_world

        start = Lanelet2Pose(rm.CROSSWALK_W, 2.0)
        goal = Lanelet2Pose(lanelet_id=rm.CROSSWALK_E, s=10.0)
        walker = self._walker(start)
        walker.route_to(_OpenWorld(), goal)

        walk = walker._walk
        here, there = to_carla_world(start), to_carla_world(goal)
        assert (walk.xs[0], walk.ys[0]) == pytest.approx((here.x, here.y))
        assert (walk.xs[-1], walk.ys[-1]) == pytest.approx((there.x, there.y))
        assert walker.walking

    def test_through_a_waypoint(self, loaded: None) -> None:
        from autoware_carla_scenario.coordinate.transform import to_carla_world

        via = Lanelet2Pose(lanelet_id=rm.CROSSWALK_W, s=12.0)
        walker = self._walker(Lanelet2Pose(rm.CROSSWALK_W, 2.0))
        walker.route_to(
            _OpenWorld(), Lanelet2Pose(rm.CROSSWALK_E, 10.0), waypoints=[via]
        )

        at = to_carla_world(via)
        walk = walker._walk
        assert (
            min(math.hypot(x - at.x, y - at.y) for x, y in zip(walk.xs, walk.ys)) < 1e-6
        )

    def test_it_steers_along_the_walk_and_stops_on_arrival(self, loaded: None) -> None:
        walker = self._walker(Lanelet2Pose(rm.CROSSWALK_W, 2.0))
        walker.route_to(
            _OpenWorld(), Lanelet2Pose(rm.CROSSWALK_E, 10.0), walking_speed=1.2
        )
        walker.walk_on()
        (control,) = walker._walker.controls
        assert control.speed > 0.0 and walker.walking

        # Put it at the end of its walk: it stands still and is done.
        walk = walker._walk
        walker._walker._transform = carla.Transform(
            carla.Location(x=walk.xs[-1], y=walk.ys[-1], z=walk.zs[-1])
        )
        walker.walk_on()
        assert walker._walker.controls[-1].speed == 0.0
        assert not walker.walking

    def test_an_unspawned_walker_has_no_walk(self, loaded: None) -> None:
        from autoware_carla_scenario.entity import (
            PedestrianEntity,
            PedestrianEntityConfig,
            SpawnTransform,
        )

        walker = PedestrianEntity(
            PedestrianEntityConfig(
                role_name="walker1", spawn_location=SpawnTransform(carla.Transform())
            )
        )
        walker.route_to(_OpenWorld(), Lanelet2Pose(rm.CROSSWALK_E, 10.0))
        assert not walker.walking


class TestTheRoutingActionWalks:
    def test_it_walks_until_the_walk_ends(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from autoware_carla_scenario.action_state import ActionState
        from autoware_carla_scenario.actions.routing import RoutingAction
        from autoware_carla_scenario.entity import registry
        from autoware_carla_scenario.entity.pedestrian_entity import PedestrianEntity

        calls: list[Any] = []

        class _Walker(PedestrianEntity):
            steps_left = 3

            @property
            def walking(self) -> bool:
                return self.steps_left > 0

            def route_to(self, world, goal, **kwargs):  # noqa: ANN001, ANN003
                calls.append(("route_to", kwargs["walking_speed"]))

            def walk_on(self, speed_mps: float | None = None) -> None:
                calls.append("walk_on")
                self.steps_left -= 1

        monkeypatch.setattr(registry, "_VEHICLES", {})
        monkeypatch.setattr(registry, "_PEDESTRIANS", {})
        walker = _Walker.__new__(_Walker)
        # Spawned: a walk is planned from where its actor stands, and one
        # with no actor yet is waited for (#4130).
        standing = SimpleNamespace(
            location=SimpleNamespace(x=0.0, y=0.0, z=0.0),
            rotation=SimpleNamespace(yaw=0.0, pitch=0.0, roll=0.0),
        )
        walker._walker = SimpleNamespace(id=1, get_transform=lambda: standing)  # type: ignore[assignment]
        registry.register_entity("walker1", walker)

        action = RoutingAction("walker1", Lanelet2Pose(3, 7.0), walking_speed=0.9)
        assert action.needs_tick_loop
        action.tick(object(), 0.0)  # type: ignore[arg-type]
        assert calls == [("route_to", 0.9)]
        assert action.reissues_while_running

        for t in (0.05, 0.1, 0.15, 0.2, 0.25):
            action.tick(object(), t)  # type: ignore[arg-type]
        assert calls.count("walk_on") == 3
        assert action.state is ActionState.COMPLETE

    def test_a_walking_speed_must_be_positive(self) -> None:
        from autoware_carla_scenario.actions.routing import RoutingAction

        with pytest.raises(ValueError, match="walking_speed"):
            RoutingAction("walker1", Lanelet2Pose(3, 7.0), walking_speed=0.0)


class TestAnActionThatNeedsTheLoop:
    def test_registered_for_init_it_runs_on_the_loop(self) -> None:
        """A pedestrian routed from the start: walking needs the ticks."""
        from autoware_carla_scenario.actions import TurnAction
        from autoware_carla_scenario.scenario_base import BaseScenario
        from autoware_carla_scenario.traffic import TurnDirection

        class _Looping(TurnAction):
            @property
            def needs_tick_loop(self) -> bool:
                return True

        class _Scenario(BaseScenario):
            def setup(self) -> None: ...

            def is_done(self) -> bool:
                return False

        scenario = _Scenario.__new__(_Scenario)
        scenario._init_actions = []
        scenario._init_callbacks = []
        scenario._pre_tick_actions = []
        scenario._pre_tick_callbacks = []
        scenario._traffic_backend = None
        scenario._follows_tire_friction = True

        looping = _Looping("walker1", TurnDirection.LEFT)
        plain = TurnAction("walker1", TurnDirection.LEFT)
        scenario.register_init(looping)
        scenario.register_init(plain)
        assert scenario._pre_tick_actions == [looping]
        assert scenario._init_actions == [plain]
