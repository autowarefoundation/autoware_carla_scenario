"""Entity selectors: a document's ``selectors``, picked each tick
(``autoware_carla_scenario.actions.entity_selection``)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from collections.abc import Iterator
from typing import Any, Optional
from unittest.mock import MagicMock

import pytest

from autoware_carla_scenario.actions import entity_selection
from autoware_carla_scenario.actions.entity_selection import (
    EntitySelectionAction,
    Selector,
    SelectorCandidate,
)
from autoware_carla_scenario.authoring.compiler import compile_document
from autoware_carla_scenario.authoring.models import ScenarioDocument
from autoware_carla_scenario.authoring.validator import validate_document
from autoware_carla_scenario.conditions.base import BaseCondition, ScenarioResult
from autoware_carla_scenario.entity_role import (
    clear_selected,
    resolve_selected,
    selected,
    set_selected,
)


def _document(**changes: Any) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "version": 1,
        "id": "selectors",
        "entities": [
            {"id": "ego", "kind": "ego", "spawn": {"lanelet_id": 1}},
            {"id": "npc", "kind": "vehicle", "spawn": {"lanelet_id": 1}},
            {"id": "other", "kind": "vehicle", "spawn": {"lanelet_id": 1}},
            {"id": "walker", "kind": "pedestrian", "spawn": {"lanelet_id": 1}},
        ],
        "selectors": [
            {
                "id": "ahead_of_npc",
                "pick": {"type": "nearest_ahead", "of": "npc"},
                "where": {
                    "type": "speed",
                    "params": {
                        "entity": "$candidate",
                        "rule": "greater_than",
                        "value": 1.0,
                    },
                },
            }
        ],
        "actions": [
            {
                "id": "follow",
                "type": "set_relative_speed",
                "actor": "npc",
                "params": {
                    "relative_to": "ahead_of_npc",
                    "delta_kmh": 7.2,
                    "continuous": True,
                    "max_kmh": 36.0,
                    "otherwise_kmh": 36.0,
                },
            }
        ],
        "assertions": {
            "pass": [
                {
                    "type": "elapsed_time",
                    "params": {"rule": "greater_than", "duration_seconds": 5.0},
                }
            ],
            "fail": [],
        },
    }
    doc.update(changes)
    return doc


def _errors(doc: dict[str, Any]) -> list[str]:
    report = validate_document(ScenarioDocument.model_validate(doc))
    return [f"{i.path}: {i.message}" for i in report.errors]


class TestDocument:
    def test_a_selector_is_written_and_read_back(self) -> None:
        doc = ScenarioDocument.model_validate(_document())
        again = ScenarioDocument.model_validate(doc.to_yaml_dict())
        assert again.selectors == doc.selectors

    def test_a_document_without_one_writes_none(self) -> None:
        doc = ScenarioDocument.model_validate(_document(selectors=[]))
        assert "selectors" not in doc.to_yaml_dict()

    def test_the_default_kinds_are_the_road_s_vehicles(self) -> None:
        doc = ScenarioDocument.model_validate(_document())
        assert doc.selectors[0].kinds == ["ego", "vehicle"]


class TestValidation:
    def test_an_entity_field_may_name_a_selector(self) -> None:
        assert _errors(_document()) == []

    def test_an_actor_may_not(self) -> None:
        doc = _document()
        doc["actions"][0]["actor"] = "ahead_of_npc"
        assert any("actor" in e for e in _errors(doc))

    def test_a_selector_may_not_take_an_entity_s_id(self) -> None:
        doc = _document()
        doc["selectors"][0]["id"] = "other"
        assert any("is an entity's" in e for e in _errors(doc))

    def test_two_selectors_may_not_share_an_id(self) -> None:
        doc = _document()
        doc["selectors"].append(dict(doc["selectors"][0]))
        assert any("Duplicate selector id" in e for e in _errors(doc))

    @pytest.mark.parametrize("pick", [{"type": "nearest"}, {"type": "nearest_ahead"}])
    def test_a_measured_pick_needs_an_entity(self, pick: dict[str, Any]) -> None:
        doc = _document()
        doc["selectors"][0]["pick"] = pick
        assert any("pick.of" in e for e in _errors(doc))

    def test_the_pick_measures_from_an_entity_not_a_selector(self) -> None:
        doc = _document()
        doc["selectors"][0]["pick"]["of"] = "ahead_of_npc"
        assert any("not from another selector" in e for e in _errors(doc))

    def test_first_reads_no_entity(self) -> None:
        doc = _document()
        doc["selectors"][0]["pick"] = {"type": "first", "of": "npc"}
        assert any("of is not read" in e for e in _errors(doc))

    @pytest.mark.parametrize("within", [0.0, -5.0, float("inf")])
    def test_within_is_a_positive_distance(self, within: float) -> None:
        doc = _document()
        doc["selectors"][0]["pick"]["within_m"] = within
        assert any("within_m" in e for e in _errors(doc))

    def test_within_is_a_measured_pick_s(self) -> None:
        """``first`` measures nothing, so a ``within_m`` there would be
        ignored: refused, as ``same_lane`` off ``nearest_ahead`` is (#4569)."""
        doc = _document()
        doc["selectors"][0]["pick"] = {"type": "first", "within_m": 10}
        errors = _errors(doc)
        assert any(
            "pick.within_m" in e and "first is measured from nothing" in e
            for e in errors
        )
        for pick in ("nearest", "nearest_ahead"):
            doc["selectors"][0]["pick"] = {"type": pick, "of": "npc", "within_m": 10}
            assert not any("within_m" in e for e in _errors(doc))

    def test_same_lane_is_nearest_ahead_s(self) -> None:
        doc = _document()
        doc["selectors"][0]["pick"] = {
            "type": "nearest",
            "of": "npc",
            "same_lane": False,
        }
        assert any("same_lane" in e for e in _errors(doc))

    def test_a_selector_needs_a_kind(self) -> None:
        doc = _document()
        doc["selectors"][0]["kinds"] = []
        assert any("at least one kind" in e for e in _errors(doc))

    def test_the_candidate_stands_only_in_a_where(self) -> None:
        doc = _document()
        doc["actions"][0]["params"]["relative_to"] = "$candidate"
        assert any("only in a selector's where" in e for e in _errors(doc))

    def test_a_where_is_checked_as_a_condition(self) -> None:
        doc = _document()
        doc["selectors"][0]["where"]["params"]["entity"] = "nobody"
        assert any(
            e.startswith("selectors[0].where") and "unknown entity" in e
            for e in _errors(doc)
        )

    def test_a_where_naming_a_disabled_entity_is_warned_of(self) -> None:
        """#4664: a where that names an entity disabled in some cases sees no
        such actor there, as a trigger does."""
        doc = _document()
        doc["entities"][2]["enabled"] = False
        doc["selectors"][0]["where"] = {
            "type": "entity_distance",
            "params": {
                "source": "$candidate",
                "target": "other",
                "rule": "less_than",
                "distance": 10.0,
            },
        }
        report = validate_document(ScenarioDocument.model_validate(doc))
        assert [i.path for i in report.warnings if "disabled in some" in i.message] == [
            "selectors[0].where"
        ]
        assert not any(i.path.startswith("selectors") for i in report.errors)

    def test_an_initialization_action_may_not_read_one(self) -> None:
        doc = _document()
        doc["actions"][0]["phase"] = "init"
        assert any("initialization-phase" in e for e in _errors(doc))


class TestCompilation:
    def test_fields_naming_a_selector_hold_its_role(self) -> None:
        compiled = compile_document(ScenarioDocument.model_validate(_document()))
        (action,) = compiled.actions
        assert action.params["relative_to"] == "selector:ahead_of_npc"
        assert "ahead_of_npc" not in compiled.roles

    def test_each_candidate_has_its_own_where(self) -> None:
        compiled = compile_document(ScenarioDocument.model_validate(_document()))
        (selector,) = compiled.selectors
        assert selector.role == "selector:ahead_of_npc"
        assert selector.of_role == compiled.roles["npc"]
        # The ego and the other vehicle: not the pick's own entity, nor the
        # pedestrian, which is not of the selector's kinds.
        assert [c.entity_id for c in selector.candidates] == ["ego", "other"]
        for candidate in selector.candidates:
            assert candidate.where is not None
            assert candidate.where.params["entity"] == candidate.role

    def test_a_disabled_entity_is_no_candidate(self) -> None:
        doc = _document()
        doc["entities"][2]["enabled"] = False
        compiled = compile_document(ScenarioDocument.model_validate(doc))
        assert [c.entity_id for c in compiled.selectors[0].candidates] == ["ego"]


class _Holds(BaseCondition):
    """A condition whose answer the test sets; counts its checks."""

    def __init__(self, holds: bool) -> None:
        super().__init__(label="holds")
        self.holds = holds
        self.checks = 0

    def check(self, world: Any, elapsed: float) -> Optional[ScenarioResult]:
        self.checks += 1
        if not self.holds:
            return None
        return ScenarioResult(passed=True, message="holds", elapsed_seconds=elapsed)


@pytest.fixture
def scene(monkeypatch: pytest.MonkeyPatch) -> Iterator[dict[str, Any]]:
    """The actors in the scene by role name, and each one's measure from
    the pick's entity."""
    actors: dict[str, Any] = {}
    measures: dict[str, Optional[float]] = {}

    def present(world: Any, role: str) -> Any:
        return actors.get(role)

    def measure(selector: Any, of: Any, actor: Any) -> Optional[float]:
        return measures.get(actor.role)

    monkeypatch.setattr(entity_selection, "find_present_actor_by_role_name", present)
    monkeypatch.setattr(entity_selection, "_measure", measure)
    for role in ("npc1", "npc2", "npc3"):
        actor = MagicMock()
        actor.role = role
        actors[role] = actor
    yield {"actors": actors, "measures": measures}
    clear_selected()


def _selector(*candidates: SelectorCandidate, **kwargs: Any) -> Selector:
    kwargs.setdefault("of", "npc1")
    return Selector(role="selector:lead", candidates=candidates, **kwargs)


class TestPicking:
    def test_the_nearest_is_picked(self, scene: dict[str, Any]) -> None:
        scene["measures"].update({"npc2": 30.0, "npc3": 12.0})
        action = EntitySelectionAction(
            (_selector(SelectorCandidate("npc2"), SelectorCandidate("npc3")),)
        )
        action.tick(MagicMock(), 0.0)
        assert selected("selector:lead") == "npc3"
        assert resolve_selected("selector:lead") == "npc3"

    def test_a_candidate_its_where_leaves_out_is_not(
        self, scene: dict[str, Any]
    ) -> None:
        scene["measures"].update({"npc2": 30.0, "npc3": 12.0})
        slow = _Holds(False)
        action = EntitySelectionAction(
            (_selector(SelectorCandidate("npc2"), SelectorCandidate("npc3", slow)),)
        )
        action.tick(MagicMock(), 0.0)
        assert selected("selector:lead") == "npc2"

    def test_every_where_is_checked_every_tick(self, scene: dict[str, Any]) -> None:
        """Whether or not its candidate is in the scene: one counting time
        counts every tick."""
        del scene["actors"]["npc3"]
        where = _Holds(True)
        action = EntitySelectionAction((_selector(SelectorCandidate("npc3", where)),))
        for tick in range(3):
            action.tick(MagicMock(), tick * 0.1)
        assert where.checks == 3
        assert selected("selector:lead") is None

    def test_one_not_measured_or_too_far_is_not(self, scene: dict[str, Any]) -> None:
        scene["measures"].update({"npc2": None, "npc3": 60.0})
        action = EntitySelectionAction(
            (
                _selector(
                    SelectorCandidate("npc2"), SelectorCandidate("npc3"), within_m=50.0
                ),
            )
        )
        action.tick(MagicMock(), 0.0)
        assert selected("selector:lead") is None
        assert resolve_selected("selector:lead") == "selector:lead"

    def test_with_the_measured_entity_gone_nothing_is(
        self, scene: dict[str, Any]
    ) -> None:
        del scene["actors"]["npc1"]
        scene["measures"]["npc2"] = 5.0
        action = EntitySelectionAction((_selector(SelectorCandidate("npc2")),))
        action.tick(MagicMock(), 0.0)
        assert selected("selector:lead") is None

    def test_a_tie_goes_to_the_earlier(self, scene: dict[str, Any]) -> None:
        scene["measures"].update({"npc2": 10.0, "npc3": 10.0})
        action = EntitySelectionAction(
            (_selector(SelectorCandidate("npc3"), SelectorCandidate("npc2")),)
        )
        action.tick(MagicMock(), 0.0)
        assert selected("selector:lead") == "npc3"

    def test_first_takes_the_first_in_the_scene(self, scene: dict[str, Any]) -> None:
        del scene["actors"]["npc2"]
        action = EntitySelectionAction(
            (
                _selector(
                    SelectorCandidate("npc2"),
                    SelectorCandidate("npc3"),
                    pick="first",
                    of=None,
                ),
            )
        )
        action.tick(MagicMock(), 0.0)
        assert selected("selector:lead") == "npc3"

    def test_the_pick_follows_the_scene(self, scene: dict[str, Any]) -> None:
        scene["measures"].update({"npc2": 30.0})
        action = EntitySelectionAction((_selector(SelectorCandidate("npc2")),))
        action.tick(MagicMock(), 0.0)
        scene["measures"]["npc2"] = None
        action.tick(MagicMock(), 0.1)
        assert selected("selector:lead") is None
        assert action.picks() == {"selector:lead": {"npc2": 1, None: 1}}

    def test_reset_and_close_forget_the_picks(self, scene: dict[str, Any]) -> None:
        scene["measures"]["npc2"] = 3.0
        where = _Holds(True)
        action = EntitySelectionAction((_selector(SelectorCandidate("npc2", where)),))
        action.tick(MagicMock(), 0.0)
        action.close()
        assert selected("selector:lead") is None
        set_selected("selector:lead", "npc2")
        action.reset()
        assert selected("selector:lead") is None
        assert action.picks() == {}

    def test_it_takes_no_control(self) -> None:
        action = EntitySelectionAction(())
        assert action._control_claims() == []


REPO = Path(__file__).resolve().parents[3]


@pytest.mark.slow
def test_a_selector_picks_on_mini_carla(tmp_path: Path) -> None:
    """The cut-in starter with a selector of the vehicle ahead of the ego:
    on mini_carla it picks the NPC once it has cut in."""
    pytest.importorskip("stl_driver")
    from autoware_carla_scenario.authoring.persistence import dump_document_yaml
    from autoware_carla_scenario.authoring.starter import new_document
    from autoware_carla_scenario.carla_release import MINI_CARLA_CLIENT_REF
    from autoware_carla_scenario.examples.run import client_environment

    doc = new_document()
    data = doc.to_yaml_dict()
    ego = next(e["id"] for e in data["entities"] if e["kind"] == "ego")
    data["selectors"] = [
        {
            "id": "ahead_of_ego",
            "kinds": ["vehicle"],
            "pick": {"type": "nearest_ahead", "of": ego, "within_m": 60.0},
        }
    ]
    doc_path = tmp_path / "doc.yaml"
    doc_path.write_text(
        dump_document_yaml(ScenarioDocument.model_validate(data)), encoding="utf-8"
    )
    env = client_environment(MINI_CARLA_CLIENT_REF)
    done = subprocess.run(
        [
            sys.executable,
            "-m",
            "autoware_carla_scenario.authoring.preview",
            str(doc_path),
            "-o",
            str(tmp_path / "run"),
            "--xodr",
            str(REPO / "data" / "nishishinjuku_carla.xodr"),
            "--osm",
            str(REPO / "data" / "nishishinjuku.osm"),
        ],
        capture_output=True,
        text=True,
        env=env,
        cwd=tmp_path,
        timeout=600,
        check=False,
    )
    result = json.loads(done.stdout.strip().splitlines()[-1])
    assert result["result"] is not None, done.stderr[-4000:]
    log = "\n".join(
        p.read_text(encoding="utf-8") for p in (tmp_path / "run").rglob("run.log")
    )
    (summary,) = [
        line
        for line in log.splitlines()
        if "Selector 'selector:ahead_of_ego' picked" in line
    ]
    assert "'npc1' for" in summary, summary
